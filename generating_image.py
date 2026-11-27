from PIL import Image
from IPython.display import display

img = Image.open("output/gpu_raytrace.ppm")
display(img)
