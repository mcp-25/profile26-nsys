/*******************************************************************
 *                                                                 *
 * MODIFIED by LB bellenlau - CINECA                               *
 * FROM https://github.com/davidhenty/cfd                          *
 * Licensed under the Apache License, Version 2.0 (see LICENSE)    *
 * added NVTX ranges                                               *
 *                                                                 *
 ******************************************************************/
#include <stdio.h>
#include <nvtx3/nvToolsExt.h>

#include "jacobi.h"

double deltasq(double **newarr, double **oldarr, int m, int n)
{
  int i, j;

  double dsq=0.0;
  double tmp;

  nvtxRangePushA("deltasq");
  for(i=1;i<=m;i++)
    {
      for(j=1;j<=n;j++)
	{
	  tmp = newarr[i][j]-oldarr[i][j];
	  dsq += tmp*tmp;
        }
    }

  nvtxRangePop();
  return dsq;
}
