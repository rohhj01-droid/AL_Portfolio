# Data

The data files are not stored in this repository. Download them into this folder before running the experiments.

```bash
curl -L -o data/hospital_lyon_contacts.dat.gz http://www.sociopatterns.org/assets/data/hospital_lyon_contacts.dat.gz
curl -L -o data/email-Eu-core.txt.gz https://snap.stanford.edu/data/email-Eu-core.txt.gz
```

## 1. SocioPatterns hospital ward contact network (main experiment)

- Page: http://www.sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/
- File: `hospital_lyon_contacts.dat.gz` (32,424 lines)
- Format: one line per 20-second contact, `t i j Si Sj`. `t` is the end of the interval in seconds, `i` and `j` are anonymous IDs, `Si` and `Sj` are roles (NUR, PAT, MED, ADM)
- License: CC BY-NC-SA 3.0. Please cite Vanhems et al. (2013) when you use it

After downloading, this should print 75 people (NUR 27, MED 11, ADM 8, PAT 29), 1,139 edges and 32,424 contact intervals:

```python
from data import load_ward, summary
print(summary(load_ward("data/hospital_lyon_contacts.dat.gz")))
```

## 2. SNAP email-Eu-core (speed test only)

- Page: https://snap.stanford.edu/data/email-Eu-core.html
- File: `email-Eu-core.txt.gz` (1,005 nodes, 25,571 directed edges)
- `load_edge_list` drops self-loops and makes the graph undirected. 19 people then have no edge to anyone else, so the graph we use has 986 nodes and 16,064 edges, all with weight 1
