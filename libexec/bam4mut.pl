use strict;
use warnings;

use Getopt::Std;
use FindBin qw($RealBin);
use vars qw($opt_i $opt_o $opt_m);
getopts('i:o:m:');

# Explicit generic/10x modes share the Python classifier. Without -m, preserve
# the primary-only ASTRO implementation below, including its paired-end validation.
if (defined $opt_m) {
    die "[ERROR] -m must be all or tenx\n" unless $opt_m eq 'all' || $opt_m eq 'tenx';
    die "[ERROR] Explicit mapping mode requires -i and -o\n" unless defined $opt_i && defined $opt_o;
    exec 'python3', "$RealBin/bam4mut_complex.py",
        '--input-bam', $opt_i, '--output-bam', $opt_o, '--mapping-policy', $opt_m;
    die "[ERROR] Cannot execute shared BAM mapping filter: $!\n";
}

die "[ERROR] bam4mut.pl requires -i <input.bam> and -o <output.bam>\n" unless defined $opt_i && defined $opt_o;
die "[ERROR] Input BAM not found: $opt_i\n" unless -f $opt_i;

my $FILTER_FLAG_MASK = 0x4 | 0x100 | 0x800;

# For a pipe, open() only fails on fork; a samtools error is visible only in close().
sub close_pipe_or_die {
    my ($fh, $what, $allow_sigpipe) = @_;
    return if close($fh);
    my $io_error = $!;
    my $status = $?;
    if ($allow_sigpipe && !$io_error && ($status & 127) == 13) {
        return;    # reader stopped early on purpose; samtools got SIGPIPE
    }
    my $detail = $io_error
        ? "I/O error: $io_error"
        : (($status & 127) ? "killed by signal " . ($status & 127) : "exit status " . ($status >> 8));
    die "[ERROR] $what failed ($detail)\n";
}

open(my $layout_bam, "-|", "samtools", "view", "-h", $opt_i) or die "Cannot process input BAM file: $opt_i";

my $is_paired = 0;
my $saw_header = 0;
while (my $line = <$layout_bam>) {
    if ($line =~ /^\@/) {
        $saw_header = 1;
        next;
    }
    my @fields = split(/\t/, $line);
    next if ($fields[1] & $FILTER_FLAG_MASK);
    $is_paired = (($fields[1] & 1) ? 1 : 0);
    last;
}
close_pipe_or_die($layout_bam, "samtools view (layout detection) on $opt_i", 1);
die "[ERROR] No SAM header could be read from $opt_i\n" unless $saw_header;

if ($is_paired) {
    open(my $bam, "-|", "samtools", "view", "-h", $opt_i) or die "Cannot process input BAM file: $opt_i";
    open(my $modified_bam, "|-", "samtools", "view", "-b", "-o", $opt_o, "-") or die "Cannot write to output BAM file: $opt_o";

    my %mapped_primary_count;
    while (my $line = <$bam>) {
        next if $line =~ /^\@/;

        my @fields = split(/\t/, $line);
        my $flag = int($fields[1]);
        next if ($flag & $FILTER_FLAG_MASK);

        my $qname = $fields[0];
        $mapped_primary_count{$qname}{total} += 1;
        if ($flag & 0x40) {
            $mapped_primary_count{$qname}{r1} += 1;
        } elsif ($flag & 0x80) {
            $mapped_primary_count{$qname}{r2} += 1;
        } else {
            $mapped_primary_count{$qname}{other} += 1;
        }
    }
    close_pipe_or_die($bam, "samtools view on $opt_i");

    my %drop_qname;
    my @invalid_paired_examples;
    my $invalid_paired_count = 0;
    for my $qname (keys %mapped_primary_count) {
        my $count = int($mapped_primary_count{$qname}{total} || 0);
        my $drop = 0;
        my $r1 = int($mapped_primary_count{$qname}{r1} || 0);
        my $r2 = int($mapped_primary_count{$qname}{r2} || 0);
        my $other = int($mapped_primary_count{$qname}{other} || 0);
        my @reasons;

        push @reasons, "primary_R1=$r1" if $r1 > 1;
        push @reasons, "primary_R2=$r2" if $r2 > 1;
        push @reasons, "primary_other=$other" if $other > 0;
        push @reasons, "primary_total=$count" if $count > 2;

        if (@reasons) {
            $drop = 1;
            $invalid_paired_count += 1;
            if (@invalid_paired_examples < 10) {
                push @invalid_paired_examples, $qname . "(" . join(",", @reasons) . ")";
            }
        }

        if ($drop) {
            $drop_qname{$qname} = 1;
        }
    }

    if ($invalid_paired_count > 0) {
        die "[ERROR] bam4mut simple found invalid paired-end primary structure for "
          . $invalid_paired_count
          . " QNAME(s). Examples: "
          . join(", ", @invalid_paired_examples)
          . ". Allowed structure is at most one primary R1 (0x40) and at most one primary R2 (0x80) per QNAME.\n";
    }

    open(my $bam2, "-|", "samtools", "view", "-h", $opt_i) or die "Cannot process input BAM file: $opt_i";
    while (my $line = <$bam2>) {
        if ($line =~ /^\@/) {
            print $modified_bam "$line";
            next;
        } else {
            my @fields = split(/\t/, $line);
            my $flag = int($fields[1]);
            next if ($flag & $FILTER_FLAG_MASK);
            next if exists $drop_qname{$fields[0]};

            print $modified_bam join("\t", @fields);
        }
    }

    close_pipe_or_die($bam2, "samtools view on $opt_i");
    close_pipe_or_die($modified_bam, "samtools view -b (writing $opt_o)");
} else {
    open(my $bam, "-|", "samtools", "view", "-h", $opt_i) or die "Cannot process input BAM file: $opt_i";
    open(my $modified_bam, "|-", "samtools", "view", "-b", "-o", $opt_o, "-") or die "Cannot write to output BAM file: $opt_o";

    my %dedup;
    while (my $line = <$bam>) {
        unless ($line =~ /^\@/) {
            my @fields = split(/\t/, $line);
            if ($fields[1] & $FILTER_FLAG_MASK) {
                next;
            }
            if (exists($dedup{$fields[0]})) {
                $dedup{$fields[0]} = 2;
            }else{
                $dedup{$fields[0]} = 1;
            }
        }
    }
    close_pipe_or_die($bam, "samtools view on $opt_i");

    open(my $bam2, "-|", "samtools", "view", "-h", $opt_i) or die "Cannot process input BAM file: $opt_i";
    while (my $line = <$bam2>) {
        if ($line =~ /^\@/) {
            print $modified_bam "$line";
        } else {
            my @fields = split(/\t/, $line);
            if ($fields[1] & $FILTER_FLAG_MASK) {
                next;
            }
            if ($dedup{$fields[0]} == 2) {
                next;
            }
            print $modified_bam join("\t", @fields);
        }
    }

    close_pipe_or_die($bam2, "samtools view on $opt_i");
    close_pipe_or_die($modified_bam, "samtools view -b (writing $opt_o)");
}

exit 0;
