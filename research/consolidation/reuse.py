"""Index source names, declared reuse edges and fold roles. Never infer independence from a name."""
from collections import defaultdict
from .registry import OUT, read_csv, get_records
from .inventory import write

SUPPLEMENT={
  ("006","005"):("research/protocols/006.md:25","005 saved training diagnostics, new synthetic credit queries"),
  ("076","075"):("research/076.md:37","120 saved states in a secondary analysis"),
  ("195","151"):("research/195.md:5","mobility, UCI 116, US Census 1990"),
  ("204","199"):("research/204.md:7","three synthetic laws in a serialization audit"),
  ("204","195"):("research/204.md:7","mobility in a serialization audit"),
  ("213","151"):("research/213.md:5","mobility, UCI 116, US Census 1990"),
  ("213","204"):("research/204.md:7","mobility, shared via 195 and 151"),
  ("240","239"):("research/240.md:5","three separate transfer tasks of 239"),
  ("243","242"):("research/242.md:67","Jannis only, outside the 108 main tasks"),
  ("248","247"):("research/248.md:42","247 used during development before 18 additional sources")}


def build():
    index=defaultdict(set)
    keys={}
    for row in read_csv(OUT/"sources.csv"):
        key=row["source_key"]
        if keys.setdefault(key,row["source"])!=row["source"]:
            raise ValueError("Source key collision")
        index[key].add(row["study"])
    rows=[]
    for k,v in sorted(index.items(),key=lambda i:(-len(i[1]),i[0])):
        rows.append(dict(source_key=k,source=keys[k],first=min(v),last=max(v),
                         positions=len(v),studies=" ".join(sorted(v))))
    write(OUT/"source_mentions.csv",rows)
    cards={c["id"]:c for c in get_records()}
    linked=[]
    for c in cards.values():
        for label,parent in c["links"]:
            if label!="reuses_data":
                continue
            other=cards[parent]
            common=set(c["sources"]) & set(other["sources"])
            reference,note=SUPPLEMENT.get((c["id"],parent),("",""))
            if not common and not reference:
                raise ValueError("Unexplained reuse without a common name")
            linked.append(dict(current=c["id"],prior=parent,overlap_exact_names=len(common),
                source_names=" | ".join(sorted(common)),current_ref=c["refs"][0],prior_ref=other["refs"][0],
                extra_reference=reference,explanation=note))
    write(OUT/"source_reuse.csv",linked)
    print("names",len(rows),"repeated",sum(r["positions"]>1 for r in rows),
          "declared_reuse",len(linked),"with_name_overlap",sum(r["overlap_exact_names"]>0 for r in linked))


if __name__=="__main__":
    build()
