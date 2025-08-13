import React, { useState, useEffect } from 'react';
import axios from 'axios';

const ModelStatus = () => {
  const [modelStatus, setModelStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [reloading, setReloading] = useState(false);

  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchModelStatus();
  }, []);

  const fetchModelStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE}/api/model/status`);
      setModelStatus(response.data);
    } catch (error) {
      console.error('Error fetching model status:', error);
    } finally {
      setLoading(false);
    }
  };

  const reloadModel = async () => {
    setReloading(true);
    try {
      await axios.post(`${API_BASE}/api/model/reload`);
      await fetchModelStatus();
    } catch (error) {
      console.error('Error reloading model:', error);
    } finally {
      setReloading(false);
    }
  };

  if (loading) {
    return (
      <div className="bg-white rounded-lg shadow-md p-4">
        <div className="animate-pulse">
          <div className="h-4 bg-gray-200 rounded w-1/4 mb-2"></div>
          <div className="h-3 bg-gray-200 rounded w-1/2"></div>
        </div>
      </div>
    );
  }

  if (!modelStatus) {
    return null;
  }

  const { current_model, available_models } = modelStatus;

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-gray-800">Model Status</h2>
        <button
          onClick={reloadModel}
          disabled={reloading}
          className="px-3 py-1 text-sm bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50"
        >
          {reloading ? 'Reloading...' : 'Reload Model'}
        </button>
      </div>

      {/* Current Model */}
      <div className="mb-6">
        <h3 className="text-md font-medium text-gray-700 mb-2">Current Model</h3>
        <div className={`p-3 rounded-lg border ${
          current_model.type === 'trained' 
            ? 'bg-green-50 border-green-200' 
            : 'bg-yellow-50 border-yellow-200'
        }`}>
          <div className="flex items-center justify-between">
            <div>
              <div className="font-medium text-gray-900">
                {current_model.name === 'default' ? 'Default Model' : current_model.name}
              </div>
              <div className="text-sm text-gray-600">
                Type: {current_model.type === 'trained' ? 'Trained Model' : 'Mock Model'}
              </div>
              <div className="text-sm text-gray-600">
                Classes: {current_model.classes.length}
              </div>
              {current_model.architecture && (
                <div className="text-sm text-gray-600">
                  Architecture: {current_model.architecture}
                </div>
              )}
              {current_model.training_date && (
                <div className="text-sm text-gray-600">
                  Trained: {new Date(current_model.training_date).toLocaleDateString()}
                </div>
              )}
            </div>
            <div className={`px-2 py-1 text-xs rounded-full ${
              current_model.type === 'trained' 
                ? 'bg-green-100 text-green-800' 
                : 'bg-yellow-100 text-yellow-800'
            }`}>
              {current_model.type === 'trained' ? 'Active' : 'Default'}
            </div>
          </div>
        </div>
      </div>

      {/* Available Models */}
      {available_models.length > 0 && (
        <div>
          <h3 className="text-md font-medium text-gray-700 mb-2">Available Trained Models</h3>
          <div className="space-y-2">
            {available_models.map((model, index) => (
              <div key={index} className="p-3 bg-gray-50 rounded-lg border border-gray-200">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-medium text-gray-900">{model.name}</div>
                    <div className="text-sm text-gray-600">
                      Classes: {model.num_classes} | Architecture: {model.architecture}
                    </div>
                    {model.training_date && (
                      <div className="text-sm text-gray-500">
                        Trained: {new Date(model.training_date).toLocaleDateString()}
                      </div>
                    )}
                  </div>
                  {current_model.name === model.name && (
                    <span className="px-2 py-1 text-xs bg-green-100 text-green-800 rounded-full">
                      Active
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Instructions */}
      <div className="mt-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
        <h4 className="text-sm font-medium text-blue-800 mb-2">How it works:</h4>
        <ul className="text-sm text-blue-700 space-y-1">
          <li>• Upload your CSV datasets in the <strong>Datasets</strong> tab</li>
          <li>• Train models on your data using the training interface</li>
          <li>• The system automatically uses your best trained model</li>
          <li>• Upload images to get predictions based on your trained model</li>
        </ul>
      </div>
    </div>
  );
};

export default ModelStatus;
