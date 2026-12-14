/* Accumulate monotone DTW costs in place and retain each predecessor. */
void accumulate(double *cost, unsigned char *step, int n, int m) {
    for (int i=0;i<n;i++) for (int j=0;j<m;j++) {
        if (!i && !j) continue;
        int k=i*m+j;
        double best=(i && j)?cost[k-m-1]:1e30;
        unsigned char dir=0;
        if (i && cost[k-m]+.3<best) {best=cost[k-m]+.3; dir=1;}
        if (j && cost[k-1]+.3<best) {best=cost[k-1]+.3; dir=2;}
        cost[k]+=best;
        step[k]=dir;
    }
}
