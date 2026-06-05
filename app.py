import warnings
warnings.filterwarnings('ignore')

import os
import torch
import torch.nn.functional as F
from flask import Flask, render_template, request, redirect, url_for
from PIL import Image
import numpy as np
import timm
import torch.nn as nn
import torchvision.transforms as transforms

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import re
import sqlite3

# ------------------------
# CONFIG
# ------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 224

UPLOAD_FOLDER = "static/uploads"
CAM_FOLDER = "static/cams"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CAM_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ------------------------
# TRANSFORMS
# ------------------------
eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3,1,1)),
    transforms.Normalize([0.5]*3, [0.5]*3)
])


# ------------------------
# MODEL (same as yours)
# ------------------------
class HybridXceptionConv(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.xception = timm.create_model(
            "xception", pretrained=False, num_classes=0, global_pool="avg"
        )
        self.convnext = timm.create_model(
            "convnext_tiny", pretrained=False, num_classes=0, global_pool="avg"
        )

        feat_x = self.xception.num_features
        feat_m = self.convnext.num_features

        self.classifier = nn.Sequential(
            nn.Linear(feat_x + feat_m, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        fx = self.xception(x)
        fm = self.convnext(x)
        fused = torch.cat([fx, fm], dim=1)
        return self.classifier(fused)


# ------------------------
# LOAD MODELS
# ------------------------
binary_model = HybridXceptionConv(2).to(DEVICE)
binary_model.load_state_dict(torch.load("Models/binary/hybrid.pth", map_location=DEVICE))
binary_model.eval()

multi_model = HybridXceptionConv(4).to(DEVICE)
multi_model.load_state_dict(torch.load("Models/multi/hybrid.pth", map_location=DEVICE))
multi_model.eval()

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ------------------------
# GRAD-CAM FUNCTION
# ------------------------
def generate_cam(model, input_tensor, target_class, cam_type="gradcam"):
    try:
        target_layers = [model.convnext.stages[-1].blocks[-1]]
    except:
        target_layers = [model.convnext.stages[-1]]

    if cam_type == "gradcam":
        cam = GradCAM(model=model, target_layers=target_layers)
    else:
        cam = GradCAMPlusPlus(model=model, target_layers=target_layers)

    targets = [ClassifierOutputTarget(target_class)]

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    img = input_tensor[0].permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    cam_image = show_cam_on_image(img, grayscale_cam, use_rgb=True)
    return cam_image


# ------------------------
# ROUTES
# ------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":

        if "file" not in request.files:
            return "No file uploaded"

        file = request.files["file"]

        if file.filename == "":
            return "Empty filename"

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # ------------------------
        # LOAD IMAGE
        # ------------------------
        img = Image.open(filepath).convert("L")
        tensor = eval_tf(img).unsqueeze(0).to(DEVICE)

        # ------------------------
        # STEP 1: BINARY
        # ------------------------
        with torch.no_grad():
            out_bin = binary_model(tensor)

            # Handle both cases (1 or 2 outputs)
            if out_bin.shape[1] == 1:
                prob_bin = torch.sigmoid(out_bin)[0][0].item()
            else:
                probs = torch.softmax(out_bin, dim=1)
                prob_bin = probs[0][1].item()

        is_tumor = prob_bin > 0.5
        confidence_bin = prob_bin if is_tumor else (1 - prob_bin)

        # ------------------------
        # BINARY CAM
        # ------------------------
        target_class_bin = 1 if is_tumor else 0

        cam_bin = generate_cam(binary_model, tensor, target_class_bin, "gradcam")
        campp_bin = generate_cam(binary_model, tensor, target_class_bin, "gradcampp")

        cam_bin_path = os.path.join(CAM_FOLDER, "cam_bin.jpg")
        campp_bin_path = os.path.join(CAM_FOLDER, "campp_bin.jpg")

        Image.fromarray(cam_bin).save(cam_bin_path)
        Image.fromarray(campp_bin).save(campp_bin_path)

        # ------------------------
        # NO TUMOR CASE
        # ------------------------
        if not is_tumor:
            return render_template(
                "result.html",
                image=filepath,
                prediction="No Tumor",
                confidence=round(confidence_bin * 100, 2),
                cam=cam_bin_path,
                campp=campp_bin_path
            )

        # ------------------------
        # STEP 2: MULTI CLASS
        # ------------------------
        with torch.no_grad():
            out_multi = multi_model(tensor)
            probs = F.softmax(out_multi, dim=1)

            pred_class = torch.argmax(probs).item()
            confidence_multi = probs[0][pred_class].item()

        # ------------------------
        # MULTI CAM
        # ------------------------
        cam_multi = generate_cam(multi_model, tensor, pred_class, "gradcam")
        campp_multi = generate_cam(multi_model, tensor, pred_class, "gradcampp")

        cam_multi_path = os.path.join(CAM_FOLDER, "cam_multi.jpg")
        campp_multi_path = os.path.join(CAM_FOLDER, "campp_multi.jpg")

        Image.fromarray(cam_multi).save(cam_multi_path)
        Image.fromarray(campp_multi).save(campp_multi_path)

        return render_template(
            "result.html",
            image=filepath,
            prediction=CLASS_NAMES[pred_class],
            confidence=round(confidence_multi * 100, 2),
            cam=cam_multi_path,
            campp=campp_multi_path
        )

    return render_template("home.html")




@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')

@app.route('/home')
def home():
	return render_template('home.html')

@app.route("/graphs1")
def graphs1():
    return render_template("graphs1.html")

@app.route("/graphs2")
def graphs2():
    return render_template("graphs2.html")


@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')





# ------------------------
# RUN
# ------------------------
if __name__ == "__main__":
    app.run(debug=False)