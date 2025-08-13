# DNA Disease Detection Project

A comprehensive disease detection system that combines machine learning models with a modern web interface for analyzing medical images and detecting various diseases.

## 🚀 Features

- **Image Upload & Analysis**: Upload medical images for disease detection
- **Multiple Disease Detection**: Supports various disease classifications
- **Dataset Management**: Upload and manage training datasets
- **Model Training**: Train custom models on your datasets
- **History Tracking**: Keep track of all predictions and results
- **PDF Reports**: Generate detailed PDF reports for each analysis
- **Modern Web Interface**: React-based frontend with responsive design
- **RESTful API**: FastAPI backend with comprehensive endpoints

## 🏗️ Architecture

- **Backend**: FastAPI (Python) with PyTorch models
- **Frontend**: React + Vite with Tailwind CSS
- **Models**: Pre-trained neural networks (ResNet-based)
- **Database**: File-based storage with session management
- **File Handling**: Image upload, processing, and storage

## 📁 Project Structure

```
DNA_PROJECT_DATASETUPLOADING_AND_ALSOLOADING/
├── backend/                 # FastAPI backend
│   ├── app/                # Application code
│   ├── datasets/           # Dataset storage
│   ├── uploads/            # Image uploads
│   └── requirements.txt    # Python dependencies
├── frontend/               # React frontend
│   ├── src/               # Source code
│   ├── components/        # React components
│   └── package.json       # Node.js dependencies
├── model/                  # Pre-trained models
│   └── weights/           # Model weights
└── README.md              # This file
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8+
- Node.js 16+
- npm or yarn

### Backend Setup

1. **Navigate to backend directory:**
   ```bash
   cd backend
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the backend directory:
   ```env
   SECRET_KEY=your_secret_key_here
   ```

5. **Start the backend server:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

### Frontend Setup

1. **Navigate to frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Start the development server:**
   ```bash
   npm run dev
   ```

## 🌐 Usage

### Access Points

- **Frontend Application**: http://localhost:5173
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

### Basic Workflow

1. **Upload Image**: Use the web interface to upload medical images
2. **Disease Detection**: The system analyzes the image and predicts diseases
3. **View Results**: See prediction results with confidence scores
4. **Generate Reports**: Download detailed PDF reports
5. **Manage Datasets**: Upload and train on custom datasets

## 🔧 API Endpoints

### Core Endpoints

- `POST /api/predict` - Upload image for disease prediction
- `GET /api/history` - Get prediction history
- `GET /api/model/status` - Check model status
- `POST /api/model/reload` - Reload models

### Dataset Management

- `GET /api/datasets/` - List all datasets
- `POST /api/datasets/upload` - Upload new dataset
- `POST /api/datasets/train` - Train model on dataset
- `GET /api/datasets/{id}` - Get dataset details
- `GET /api/datasets/download/{id}` - Download dataset

### Reports

- `GET /api/report/{item_id}` - Generate PDF report

## 🧠 Models

The system uses pre-trained neural networks:

- **Default Model**: ResNet-based architecture for general disease detection
- **Custom Models**: Trainable on specific datasets
- **Model Reloading**: Hot-swappable models without restart

## 📊 Supported Diseases

The system can detect various diseases including:
- COVID-19
- Pneumonia
- Tuberculosis
- And many more based on training data

## 🔒 Security Features

- CORS protection
- File type validation
- Session management
- Secure file handling

## 🚀 Deployment

### Production Setup

1. **Backend**: Use production WSGI server (Gunicorn + Uvicorn)
2. **Frontend**: Build and serve static files
3. **Environment**: Set production environment variables
4. **SSL**: Configure HTTPS for production use

### Docker (Optional)

```bash
# Build and run with Docker Compose
docker-compose up --build
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For support and questions:
- Check the API documentation at `/docs`
- Review the codebase structure
- Open an issue on GitHub

## 🔄 Updates

- **v1.0.0**: Initial release with basic disease detection
- **Future**: Enhanced models, more diseases, improved UI

---

**Note**: This is a research and educational project. For medical use, ensure compliance with healthcare regulations and validate results with medical professionals. 