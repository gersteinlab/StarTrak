import argparse
import sys
import re


parser = argparse.ArgumentParser(description="get information")
parser.add_argument("-p", "--pixelloc", help="known cell barcodes or pixels")
parser.add_argument("-c", "--enoughcount", type=int, default=1, help="minimal ALT count per variation across selected barcodes")
parser.add_argument("--min-depth", type=int, default=0, help="minimal REF + ALT count per variation across selected barcodes")
parser.add_argument(
    "--min-var-ratio",
    type=float,
    default=0.01,
    help="drop variation if total mut / total (wt + mut) is below this threshold",
)
parser.add_argument("-L", "--onlyline", action="store_true", help="only_output_first_line")
args = parser.parse_args()


VALID_PILEUP_BASES = set(",*ACGNT>")
SKIP_TOKEN_PREFIXES = (">", "*", "N")
MISSING = object()


def iter_cells(cells_str):
    start = 0
    while True:
        end = cells_str.find(",", start)
        if end == -1:
            yield cells_str[start:]
            return
        yield cells_str[start:end]
        start = end + 1


def accumulate_counts(varsin, cells, spatial_index, n_spots, raw_line):
    backup_base_count = [0] * n_spots
    backup_base_total = 0
    plain_ref_count = [0] * n_spots
    plain_ref_total = 0
    token_to_id = {}
    token_strings = []
    token_total_count = []
    token_known_total = []
    token_pixel_counts = []
    token_order = []

    cell_iter = iter_cells(cells)
    i = 0
    length = len(varsin)
    next_plus = varsin.find("+", 0)
    next_minus = varsin.find("-", 0)

    def next_sign_index(cur_plus, cur_minus):
        if cur_plus == -1:
            return cur_minus
        if cur_minus == -1:
            return cur_plus
        if cur_plus < cur_minus:
            return cur_plus
        return cur_minus

    while i < length:
        sign_idx = next_sign_index(next_plus, next_minus)
        simple_end = length if sign_idx == -1 else sign_idx - 1

        while i < simple_end:
            token = varsin[i]
            if token not in VALID_PILEUP_BASES:
                sys.exit(f"Error char\nbases_str: {varsin}\nbase: {token}\n")

            pixel = next(cell_iter, MISSING)
            if pixel is MISSING:
                sys.exit(f"Error: length of varbases and pixels do not match\nline: {raw_line}\n")

            if token in SKIP_TOKEN_PREFIXES:
                i += 1
                continue

            pi = spatial_index.get(pixel)
            if token == ",":
                if pi is not None:
                    backup_base_count[pi] += 1
                    backup_base_total += 1
                    plain_ref_count[pi] += 1
                    plain_ref_total += 1
                i += 1
                continue

            token_id = token_to_id.get(token)
            if token_id is None:
                token_id = len(token_strings)
                token_to_id[token] = token_id
                token_strings.append(token)
                token_total_count.append(0)
                token_known_total.append(0)
                token_pixel_counts.append({})
                token_order.append(token_id)

            token_total_count[token_id] += 1
            if pi is not None:
                token_known_total[token_id] += 1
                pixel_counts = token_pixel_counts[token_id]
                pixel_counts[pi] = pixel_counts.get(pi, 0) + 1
            i += 1

        if sign_idx == -1:
            break

        if sign_idx == 0:
            sys.exit(f"Error indel anchor\nbases_str: {varsin}\n")

        token_start = sign_idx - 1
        if token_start < i:
            sys.exit(f"Error indel overlap\nbases_str: {varsin}\n")

        token = varsin[token_start]
        if token not in VALID_PILEUP_BASES:
            sys.exit(f"Error char\nbases_str: {varsin}\nbase: {token}\n")

        pixel = next(cell_iter, MISSING)
        if pixel is MISSING:
            sys.exit(f"Error: length of varbases and pixels do not match\nline: {raw_line}\n")

        j = sign_idx
        while j < length and varsin[j] in "+-":
            j += 1
            num_start = j
            while j < length and varsin[j].isdigit():
                j += 1
            if num_start == j:
                sys.exit(f"Error indel length\nbases_str: {varsin}\n")
            indel_length = int(varsin[num_start:j])
            j += indel_length
            if j > length:
                sys.exit(f"Error indel sequence\nbases_str: {varsin}\n")

        token = varsin[token_start:j]
        if token in SKIP_TOKEN_PREFIXES:
            i = j
            next_plus = varsin.find("+", i)
            next_minus = varsin.find("-", i)
            continue

        pi = spatial_index.get(pixel)
        token_id = token_to_id.get(token)
        if token_id is None:
            token_id = len(token_strings)
            token_to_id[token] = token_id
            token_strings.append(token)
            token_total_count.append(0)
            token_known_total.append(0)
            token_pixel_counts.append({})
            token_order.append(token_id)

        token_total_count[token_id] += 1
        if pi is not None:
            if token.startswith((",+", ",-")):
                backup_base_count[pi] += 1
                backup_base_total += 1
            token_known_total[token_id] += 1
            pixel_counts = token_pixel_counts[token_id]
            pixel_counts[pi] = pixel_counts.get(pi, 0) + 1

        i = j
        next_plus = varsin.find("+", i)
        next_minus = varsin.find("-", i)

    if next(cell_iter, MISSING) is not MISSING:
        sys.exit(f"Error: length of varbases and pixels do not match\nline: {raw_line}\n")

    return (
        backup_base_count,
        backup_base_total,
        plain_ref_count,
        plain_ref_total,
        token_strings,
        token_total_count,
        token_known_total,
        token_pixel_counts,
        token_order,
    )


spatialorder = []
with open(args.pixelloc, 'r') as f:
    for line in f:
        thislocation = line.strip()
        spatialorder.append(thislocation)
spatial_index = {val: idx for idx, val in enumerate(spatialorder)}


if args.onlyline:
    outit = '\t'.join(spatialorder)
    print(f'pileupVAR\tvcfVAR\tSummaryRatio\t{outit}')
    sys.exit(0)


with sys.stdin as infile:

    for line in infile:
        fields = line.rstrip('\n').split('\t', 6)
        chr, position, ref, _, varsin, _, cells = fields[:7]
        thiskey0 = ':'.join([chr, position])
        (
            backup_base_count,
            backup_base_total,
            plain_ref_count,
            plain_ref_total,
            token_strings,
            token_total_count,
            token_known_total,
            token_pixel_counts,
            token_order,
        ) = accumulate_counts(varsin, cells, spatial_index, len(spatialorder), line)

        for token_id in token_order:
            if token_known_total[token_id] < args.enoughcount:
                continue

            thisvar = token_strings[token_id]
            if ("+" in thisvar or "-" in thisvar) and "N" in thisvar.upper():
                continue
            thiskey = thiskey0 + ':' + thisvar
            if thisvar.startswith(',+'):
                newvar = thisvar
                newvar = re.sub(r'^.*\d', '', newvar)
                newvar = ref + newvar
                thiskey2 = ':'.join([chr, position, ref, newvar])
            elif thisvar.startswith(',-'):
                newvar = thisvar
                newvar = re.sub(r'^.*\d', '', newvar)
                newref = ref + newvar
                thiskey2 = ':'.join([chr, position, newref, ref])
            else:
                thiskey2 = thiskey0 + ':' + ref + ':' + thisvar

            pixel_counts = token_pixel_counts[token_id]
            total_mut = token_known_total[token_id]
            # Other indels are not WT for this allele; retain their anchor REF support for SNVs.
            is_indel = "+" in thisvar or "-" in thisvar
            wt_counts = plain_ref_count if is_indel else backup_base_count
            wt_total = plain_ref_total if is_indel else backup_base_total
            total_backup = wt_total + total_mut
            if total_backup <= 0 or total_backup < args.min_depth:
                continue
            if (float(total_mut) / float(total_backup)) < float(args.min_var_ratio):
                continue
            out_fields = []
            for pi in range(len(spatialorder)):
                mut = pixel_counts.get(pi, 0)
                backup = wt_counts[pi] + mut
                if backup == 0:
                    out_fields.append("")
                else:
                    out_fields.append(f"{mut}/{backup}")
            outit = '\t'.join(out_fields)
            wholeratio = str(total_mut) + '/' + str(total_backup)
            print(f'{thiskey}\t{thiskey2}\t{wholeratio}\t{outit}')
