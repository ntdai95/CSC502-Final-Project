# Errata — Final Report

The report in this folder is the version submitted for CSC 502 on 6 September 2026
by Dai Ngo Tan, Naomi Phan and Jeremy Perkins. It is kept as submitted. The
corrections below apply to it.

## 1. The abstract and keywords attribute the algorithm to PySpark

The abstract reads "The algorithm is implemented in PySpark on a massive dataset",
and `PySpark` appears in the keyword list.

The Isolation Forest itself is implemented from the published algorithm in **NumPy**,
not in PySpark and not by calling a library implementation. PySpark's role is
upstream of the model: it reads, cleans and samples the eBird extract before any
tree is built. The distinction matters because building the trees, the subsample
size and the height limit by hand is the part of the work the report is about.

The code in this repository is the authority on this, not the abstract.

## 2. Nothing else in the report is affected

The reported result is unchanged: ROC-AUC 0.67 on 1,093,203 records, and the
finding that the model concentrated its anomaly scores in sparsely observed
geographic regions. Those figures reproduce from `outputs/` in this repository.
