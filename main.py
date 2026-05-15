import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import FastAPI, HTTPException, UploadFile, File
import io
from PIL import Image
import uvicorn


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

fashion_app =FastAPI()


@fashion_app.post('/predict')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=404, detail='File not found')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transforms(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = torch.argmax(y_pred, dim=1).item()


            return f'Answer: {class_names[pred]}'


    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    uvicorn.run(fashion_app, host="127.0.0.1", port=8003)
