import unittest
import numpy as np
from robust_segmentation import (fit_line_ols, fit_line_tls, iterative_ransac_lines,
    gradient_hough_transform, extract_peaks_nms, multi_otsu_threshold, marker_watershed)

class RobustSegmentationTests(unittest.TestCase):
    def test_line_fitting(self):
        x=np.arange(10.)
        m,c=fit_line_ols(np.column_stack([x,2*x+3]))
        np.testing.assert_allclose([m,c],[2,3])
        vx,vy,x0,y0=fit_line_tls(np.column_stack([np.full(10,4.),x]))
        self.assertAlmostEqual(abs(vy),1)
        self.assertAlmostEqual(x0,4)
    def test_ransac(self):
        np.random.seed(42)
        x=np.arange(30.)
        pts=np.vstack([np.column_stack([x,x]),np.column_stack([x,x+20])])
        models,inliers=iterative_ransac_lines(pts,2,0.1,200)
        self.assertEqual(len(models),2)
        self.assertEqual(sum(map(len,inliers)),60)
    def test_hough(self):
        edge=np.zeros((16,16));edge[:,4]=1
        acc,rho,theta=gradient_hough_transform(edge,np.zeros_like(edge),1,np.pi/180,0.01)
        p=extract_peaks_nms(acc,1,1)[0]
        self.assertEqual(acc[p],16)
        self.assertEqual(rho[p[0]],4)
    def test_otsu(self):
        data=np.array([10]*100+[110]*100+[210]*100,dtype=np.uint8)
        a,b=multi_otsu_threshold(data)
        self.assertTrue(10<=a<110<=b<210)
    def test_watershed(self):
        grad=np.ones((7,7))
        markers=np.zeros((7,7),int);markers[3,0]=1;markers[3,-1]=2
        labels=marker_watershed(grad,markers)
        self.assertEqual(labels[3,0],1)
        self.assertEqual(labels[3,-1],2)
        self.assertTrue(np.all(np.isin(labels,[-1,1,2])))
    def test_mean_shift(self):
        from robust_segmentation import mean_shift_segmentation
        np.random.seed(42)
        img=np.zeros((8,8,3),dtype=np.uint8)
        img[:,:4,0]=255
        img[:,4:,2]=255
        out=mean_shift_segmentation(img,5,20,32,20)
        self.assertEqual(out.shape,img.shape)
        self.assertEqual(out.dtype,np.uint8)
        self.assertGreater(np.abs(out[:,:4].astype(float)-out[:,4:].astype(float)).mean(),25)
