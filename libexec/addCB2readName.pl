#!/usr/bin/env perl
use strict;
use warnings;
use Getopt::Long qw(GetOptions);

my $input_bam = "";
my $output_bam = "";
my $threads = 4;
my $x_tag = "";
my $y_tag = "";

sub usage {
    return "Usage: perl addCB2readName.pl -i <input.bam> -o <output.bam> [-t threads] [--x-tag B1 --y-tag B2]\n";
}

GetOptions(
    "i|input=s"  => \$input_bam,
    "o|output=s" => \$output_bam,
    "t|threads=i" => \$threads,
    "x-tag=s" => \$x_tag,
    "y-tag=s" => \$y_tag,
) or die usage();

if ($input_bam eq "" || $output_bam eq "") {
    die usage();
}

sub shq {
    my ($s) = @_;
    $s =~ s/'/'"'"'/g;
    return "'$s'";
}

my $in_q = shq($input_bam);
my $out_q = shq($output_bam);

my $read_cmd = "samtools view -h $in_q |";
open my $IN, $read_cmd or die "[ERROR] failed to run: $read_cmd\n";

my $write_cmd = "| samtools view -b -\@ $threads -o $out_q -";
open my $OUT, $write_cmd or die "[ERROR] failed to run: $write_cmd\n";

sub get_tag_value {
    my ($fields_ref, $tag_name) = @_;
    for (my $i = 11; $i < scalar(@{$fields_ref}); $i++) {
        if ($fields_ref->[$i] =~ /^\Q$tag_name\E:[A-Za-z]:(.+)$/) {
            return $1;
        }
    }
    return "";
}

while (my $line = <$IN>) {
    if ($line =~ /^\@/) {
        print {$OUT} $line;
        next;
    }

    chomp $line;
    my @f = split(/\t/, $line);
    if ($x_tag ne "" && $y_tag ne "") {
        my $x = get_tag_value(\@f, $x_tag);
        my $y = get_tag_value(\@f, $y_tag);
        if ($x ne "" && $y ne "") {
            # Preserve paired fragment identity for mpileup overlap removal.
            # Matrix readers already strip the colon suffix; single-end is unchanged.
            $f[0] = "${x}x${y}" . (($f[1] & 1) ? ":STQ:$f[0]" : "");
        }
    } else {
        my $cb = get_tag_value(\@f, "CB");
        if ($cb eq "") {
            $cb = get_tag_value(\@f, "CR");
        }
        if ($cb ne "") {
            $f[0] = $cb . (($f[1] & 1) ? ":STQ:$f[0]" : "");
        }
    }

    print {$OUT} join("\t", @f), "\n";
}

close $IN or die "[ERROR] reading input BAM stream failed.\n";
close $OUT or die "[ERROR] writing output BAM stream failed.\n";

my $index_cmd = "samtools index -\@ $threads $out_q";
system($index_cmd) == 0 or warn "[WARN] failed to index output BAM: $output_bam\n";
