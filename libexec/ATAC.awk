BEGIN {
 if (ALTcntlow == "" || ALTcntlow < 0) ALTcntlow = 5
 if (DPcntlow == "" || DPcntlow < 0) DPcntlow = 5
}

function maxalt_from_bases(s, i,b,start,lenstr,event,count,maxcount) {
 maxcount = 0
 for (i = 1; i <= length(s); ) {
  b = toupper(substr(s, i++, 1))
  start = i
  while (substr(s, i, 1) == "+" || substr(s, i, 1) == "-") {
   if (!match(substr(s, i + 1), /^[0-9]+/)) {
    print "Invalid mpileup indel length" > "/dev/stderr"
    exit 1
   }
   lenstr = substr(s, i + 1, RLENGTH)
   i += 1 + length(lenstr) + lenstr
  }
  event = toupper(substr(s, start, i - start))
  if (b ~ /^[ACGT]$/ && ++count[b] > maxcount) maxcount = count[b]
  if (event != "") {
   if (b == "." || b == ",") { WTcount--; b = "," }
   if (++count[b event] > maxcount) maxcount = count[b event]
  }
 }
 return maxcount
}

function spot_names_from_qnames(qnames, parts,n,i,q,out) {
 n = split(qnames, parts, ",")
 out = ""
 for (i = 1; i <= n; i++) {
  q = parts[i]
  if (q ~ /\|:_:\|/) {
   sub(/^.*\|:_:\|/, "", q)
   sub(/:.*/, "", q)
  } else {
   sub(/:.*/, "", q)
  }
  if (q != "") {
   out = out (out == "" ? "" : ",") q
  }
 }
 return out
}

{
 ref = $3
 cov = $4
 bases = $5

 rmcount = bases
 gsub(/[^<>]/, "", rmcount)
 rmcount = length(rmcount)

 cov = cov - rmcount
 tmp = bases
 WTcount = gsub(/[,.]/, "", tmp)
 maxaltcount = bases ~ /[+-]/ ? maxalt_from_bases(bases) : -1
 ALTcount = cov - WTcount

 if (cov >= DPcntlow && ALTcount >= ALTcntlow) {
  if (maxaltcount < 0) maxaltcount = maxalt_from_bases(bases)
  if (maxaltcount >= ALTcntlow && maxaltcount > 0.01 * WTcount) {
   gsub(/a/,"A",$5)
   gsub(/c/,"C",$5)
   gsub(/g/,"G",$5)
   gsub(/t/,"T",$5)
   gsub(/n/,"N",$5)
   gsub(/\./,",",$5)
   gsub(/</,">",$5)

   $7 = spot_names_from_qnames($7)
   print $0
  }
 }
}
