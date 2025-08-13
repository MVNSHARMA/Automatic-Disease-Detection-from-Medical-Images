import React, { useState, useEffect } from 'react';
import axios from 'axios';

const DatasetManager = () => {
  const [datasets, setDatasets] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [selectedDatasets, setSelectedDatasets] = useState([]);
  const [trainingConfig, setTrainingConfig] = useState({
    epochs: 15,
    batch_size: 16,
    learning_rate: 1e-3,
    image_size: 224,
    model: 'resnet18'
  });
  const [training, setTraining] = useState(false);

  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchDatasets();
  }, []);

  const fetchDatasets = async () => {
    try {
      const response = await axios.get(`${API_BASE}/api/datasets/`);
      setDatasets(response.data);
    } catch (error) {
      console.error('Error fetching datasets:', error);
    }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    setUploading(true);
    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', file.name.replace('.csv', ''));

    try {
      await axios.post(`${API_BASE}/api/datasets/upload`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      fetchDatasets();
      event.target.value = '';
    } catch (error) {
      console.error('Error uploading dataset:', error);
      alert('Error uploading dataset');
    } finally {
      setUploading(false);
    }
  };

  const handleDatasetSelection = (datasetId) => {
    setSelectedDatasets(prev => 
      prev.includes(datasetId)
        ? prev.filter(id => id !== datasetId)
        : [...prev, datasetId]
    );
  };

  const startTraining = async () => {
    if (selectedDatasets.length === 0) {
      alert('Please select at least one dataset');
      return;
    }

    setTraining(true);
    try {
      const config = {
        train_csvs: selectedDatasets.map(id => {
          const dataset = datasets.find(d => d.id === id);
          return `${API_BASE}/api/datasets/download/${id}`;
        }),
        ...trainingConfig
      };

      const response = await axios.post(`${API_BASE}/api/datasets/train`, config);
      console.log('Training started:', response.data);
      alert('Training configuration validated! Check console for command.');
    } catch (error) {
      console.error('Error starting training:', error);
      alert('Error starting training');
    } finally {
      setTraining(false);
    }
  };

  const deleteDataset = async (datasetId) => {
    if (!confirm('Are you sure you want to delete this dataset?')) return;

    try {
      await axios.delete(`${API_BASE}/api/datasets/${datasetId}`);
      fetchDatasets();
    } catch (error) {
      console.error('Error deleting dataset:', error);
      alert('Error deleting dataset');
    }
  };

  return (
    <div className="max-w-6xl mx-auto p-6">
      <h1 className="text-3xl font-bold text-gray-800 mb-8">Dataset Manager</h1>
      
      {/* Upload Section */}
      <div className="bg-white rounded-lg shadow-md p-6 mb-8">
        <h2 className="text-xl font-semibold mb-4">Upload New Dataset</h2>
        <div className="flex items-center space-x-4">
          <input
            type="file"
            accept=".csv"
            onChange={handleFileUpload}
            disabled={uploading}
            className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100"
          />
          {uploading && (
            <div className="text-blue-600">Uploading...</div>
          )}
        </div>
        <p className="text-sm text-gray-600 mt-2">
          Upload CSV files with image paths and labels for training
        </p>
      </div>

      {/* Datasets List */}
      <div className="bg-white rounded-lg shadow-md p-6 mb-8">
        <h2 className="text-xl font-semibold mb-4">Available Datasets</h2>
        {datasets.length === 0 ? (
          <p className="text-gray-500">No datasets uploaded yet</p>
        ) : (
          <div className="space-y-4">
            {datasets.map((dataset) => (
              <div
                key={dataset.id}
                className={`border rounded-lg p-4 ${
                  selectedDatasets.includes(dataset.id)
                    ? 'border-blue-500 bg-blue-50'
                    : 'border-gray-200'
                }`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center space-x-4">
                    <input
                      type="checkbox"
                      checked={selectedDatasets.includes(dataset.id)}
                      onChange={() => handleDatasetSelection(dataset.id)}
                      className="w-4 h-4 text-blue-600 rounded"
                    />
                    <div>
                      <h3 className="font-medium text-gray-900">{dataset.name}</h3>
                      <p className="text-sm text-gray-600">
                        {dataset.filename} • {dataset.size} bytes • {dataset.rows || 'Unknown'} rows
                      </p>
                      {dataset.columns && (
                        <p className="text-xs text-gray-500">
                          Columns: {dataset.columns.join(', ')}
                        </p>
                      )}
                      {dataset.labels && (
                        <p className="text-xs text-gray-500">
                          Labels: {dataset.labels}
                        </p>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center space-x-2">
                    <span className={`px-2 py-1 text-xs rounded-full ${
                      dataset.status === 'ready' ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'
                    }`}>
                      {dataset.status}
                    </span>
                    <button
                      onClick={() => deleteDataset(dataset.id)}
                      className="text-red-600 hover:text-red-800 text-sm"
                    >
                      Delete
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Training Configuration */}
      {selectedDatasets.length > 0 && (
        <div className="bg-white rounded-lg shadow-md p-6 mb-8">
          <h2 className="text-xl font-semibold mb-4">Training Configuration</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Epochs
              </label>
              <input
                type="number"
                value={trainingConfig.epochs}
                onChange={(e) => setTrainingConfig(prev => ({ ...prev, epochs: parseInt(e.target.value) }))}
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                min="1"
                max="100"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Batch Size
              </label>
              <input
                type="number"
                value={trainingConfig.batch_size}
                onChange={(e) => setTrainingConfig(prev => ({ ...prev, batch_size: parseInt(e.target.value) }))}
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                min="1"
                max="64"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Learning Rate
              </label>
              <input
                type="number"
                value={trainingConfig.learning_rate}
                onChange={(e) => setTrainingConfig(prev => ({ ...prev, learning_rate: parseFloat(e.target.value) }))}
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                step="0.0001"
                min="0.0001"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Model
              </label>
              <select
                value={trainingConfig.model}
                onChange={(e) => setTrainingConfig(prev => ({ ...prev, model: e.target.value }))}
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="resnet18">ResNet18</option>
                <option value="resnet50">ResNet50</option>
                <option value="efficientnet_b0">EfficientNet-B0</option>
              </select>
            </div>
          </div>
          
          <div className="flex items-center justify-between">
            <div className="text-sm text-gray-600">
              Selected {selectedDatasets.length} dataset(s) for training
            </div>
            <button
              onClick={startTraining}
              disabled={training}
              className="bg-blue-600 text-white px-6 py-2 rounded-md hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {training ? 'Starting Training...' : 'Start Training'}
            </button>
          </div>
        </div>
      )}

      {/* Instructions */}
      <div className="bg-blue-50 rounded-lg p-6">
        <h3 className="text-lg font-semibold text-blue-800 mb-3">How to Use</h3>
        <ol className="list-decimal list-inside space-y-2 text-blue-700">
          <li>Upload your CSV files containing image paths and labels</li>
          <li>Select the datasets you want to use for training</li>
          <li>Configure training parameters (epochs, batch size, etc.)</li>
          <li>Click "Start Training" to begin the training process</li>
          <li>Monitor training progress in the console</li>
        </ol>
        <div className="mt-4 p-3 bg-blue-100 rounded">
          <p className="text-sm text-blue-800">
            <strong>Note:</strong> Make sure your CSV files have columns for image paths and labels. 
            The system will auto-detect common column names like 'image', 'path', 'label', 'class', etc.
          </p>
        </div>
      </div>
    </div>
  );
};

export default DatasetManager;

