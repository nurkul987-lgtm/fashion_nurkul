import torch
import torch.nn as nn
from torchvision import transforms
import io
from PIL import Image
import streamlit as st


transforms = transforms.Compose([
    transforms.Resize((28,28)),
    transforms.ToTensor()
])


class FashionImage(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2,2),


        nn.Conv2d(16, 16, kernel_size=3, padding=1), # Changed input channels from 1 to 16
        nn.ReLU(),
        nn.MaxPool2d(2,2),

        )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 64), # Corrected input features from 16*14*14 to 16*7*7
        nn.ReLU(),
        nn.Linear(64, 10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FashionImage().to(device)
model.load_state_dict(torch.load(f'model.pth', map_location=device))


class_names = ['T-shirt/top',
 'Trouser',
 'Pullover',
 'Dress',
 'Coat',
 'Sandal',
 'Shirt',
 'Sneaker',
 'Bag',
 'Ankle boot']

file  = st.file_uploader('Upload image', type=['png', 'jpg', 'jpeg'])
image = Image.open(file)
st.image(file)
if not file:
    st.warning('Image not found')

elif st.button('Check'):

    try:
        image_data = file.read()


        img = Image.open(io.BytesIO(image_data))
        img_tensor = transforms(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = torch.argmax(y_pred, dim=1).item()


            st.success(f'Answer: {class_names[pred]}')


    except Exception as e:
        st.error(str(e))

