void jacobistep_cuda(double **psinew, double **psi, int m, int n);
void copyback_cuda(double **psi, double **psinew, int m, int n);

void jacobistepvort(double **zetnew, double **psinew,
		    double **zet,    double** psi,
		    int m, int n, double re);

double deltasq(double **newarr, double **oldarr, int m, int n);
