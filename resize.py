import glob
from PIL import Image
import os
for files in glob.glob("/data/3D_reconstruction/coral_reconstruction/urpc/raw/*.*"):
    p,n=os.path.split(files)
    img=Image.open(files)
    rr=img.resize((3840,2176))
    rr.save(files)
    # rr.save("/data/semantic_slam/DSP-SLAM/data/URPC/urpc/jpg/"+n)


import glob
import os
import shutil
for i in range(1,len(glob.glob("/data/3D_reconstruction/coral_reconstruction/urpc/starfish/raw_jpg/raw/*.jpg"))):
    if i%3==0:
        shutil.move("/data/3D_reconstruction/coral_reconstruction/urpc/starfish/raw_jpg/raw/"+str(i).zfill(5)+".jpg",
                    "/data/3D_reconstruction/coral_reconstruction/urpc/starfish/select/"+str(i).zfill(5)+".jpg")