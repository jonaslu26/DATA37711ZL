# Homework 4

Code for Problem 2(c) and 2(d): plug-in estimate of the ATT of the job training program on 1978 earnings, with a bootstrap 95% confidence interval.

## Run

```
pip install -r requirements.txt
python att_plugin.py
```

The script downloads the LaLonde data (same source as the course ATT tutorial), so no data files are needed. The default is 200 bootstrap replicates, which takes about 45 minutes on 2 cores. For a quick check, pass a smaller number, e.g. `python att_plugin.py 5`.

## Results reported in the write-up

- Plug-in ATT: $1,077
- 95% bootstrap interval: [-$72, $2,661] (200 replicates)
