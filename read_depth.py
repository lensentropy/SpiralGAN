import glob

import numpy
import OpenEXR as exr
import Imath
def read_depth_exr_file(filepath):
    exrfile = exr.InputFile(filepath)
    raw_bytes = exrfile.channels('Z', Imath.PixelType(Imath.PixelType.FLOAT))
    depth_vector = numpy.frombuffer(raw_bytes[0], dtype=numpy.float32)
    height = exrfile.header()['displayWindow'].max.y + 1 - exrfile.header()['displayWindow'].min.y
    width = exrfile.header()['displayWindow'].max.x + 1 - exrfile.header()['displayWindow'].min.x
    depth_map = numpy.reshape(depth_vector, (height, width))
    return depth_map

import pylab as plt
import os
for files in glob.glob("/data/3D_reconstruction/agisoft/apple_video.files/0/0/depth_maps/0/*.*"):
    data=read_depth_exr_file(files)
    max_value=numpy.max(data)
    p,n=os.path.split(files)
    plt.imsave("/data/3D_reconstruction/agisoft/apple_video.files/0/0/depth_maps/depth/"+n[:-4]+".jpg",data,cmap="plasma")
# print()

import numpy as np
# chunk_trans=[[-2.9314217610879573e-01, -1.2375722405942430e-01, 9.4802521806084106e-01],
#              [9.5272869999961773e-01, -1.2062713602052916e-01, 2.7884963376795635e-01],
#              [7.9847910324807508e-02, 9.8495342201983860e-01, 1.5326796034452633e-01]]
# came_trans=[[6.9455147370867309e-01, 2.8049455311720650e-02, -7.1889601363884759e-01,-1.8266882342864184e+00],
#             [ 3.7425372496259449e-02, -9.9929541268536426e-01,-2.8319038655501561e-03, -2.5135941213764283e+00],
#             [ -7.1846892198801959e-01,-2.4938048093290976e-02, -6.9511186286429472e-01, 1.7228416167674151e+01],
#             [0, 0 ,0 ,1]]