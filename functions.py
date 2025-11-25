import os
import pickle
import numpy as np
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import DepthwiseConv2D
import json

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Create compatible DepthwiseConv2D class at module level
class CompatibleDepthwiseConv2D(DepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        # Remove 'groups' parameter if present (not supported in some TensorFlow/Keras versions)
        config = config.copy()
        config.pop('groups', None)
        return super().from_config(config)

def get_model(path):
    """
    Load Keras model with compatibility fixes for DepthwiseConv2D layers.
    Handles the 'groups' parameter that may not be supported in some versions.
    """
    # Use custom_objects by default since these models likely have the groups issue
    try:
        # Try loading with custom objects first (most models in DL_models have this issue)
        model = load_model(path, compile=False, custom_objects={'DepthwiseConv2D': CompatibleDepthwiseConv2D})
        return model
    except Exception as e:
        # If that fails, try loading normally
        try:
            model = load_model(path, compile=False)
            return model
        except (TypeError, ValueError, KeyError) as e2:
            # If it fails due to DepthwiseConv2D groups parameter, try fixing HDF5
            error_str = str(e2)
            if 'groups' in error_str or 'DepthwiseConv2D' in error_str or 'Unrecognized keyword' in error_str:
                return _load_model_with_config_fix(path, CompatibleDepthwiseConv2D)
            raise
        except Exception as e3:
            # Any other error - try HDF5 fix as last resort
            error_str = str(e3)
            if 'groups' in error_str or 'DepthwiseConv2D' in error_str or 'Unrecognized keyword' in error_str:
                return _load_model_with_config_fix(path, CompatibleDepthwiseConv2D)
            raise

def _load_model_with_config_fix(path, CompatibleDepthwiseConv2D):
    """
    Load model by fixing the config to remove unsupported parameters from HDF5 file.
    """
    if not HAS_H5PY:
        raise ImportError("h5py is required to fix model files. Please install it with: pip install h5py")
    
    import tempfile
    import shutil
    
    temp_path = path + '.tmp'
    
    try:
        shutil.copy(path, temp_path)
        
        # Read and fix the HDF5 file
        with h5py.File(temp_path, 'r+') as f:
            # Try to find and fix model_config
            if 'model_config' in f.attrs:
                model_config = json.loads(f.attrs['model_config'])
                
                # Recursively fix DepthwiseConv2D layers
                def fix_layer(layer):
                    if isinstance(layer, dict):
                        if layer.get('class_name') == 'DepthwiseConv2D':
                            if 'config' in layer and 'groups' in layer['config']:
                                del layer['config']['groups']
                        # Recursively process nested layers
                        if 'layers' in layer:
                            for l in layer['layers']:
                                fix_layer(l)
                
                fix_layer(model_config)
                
                # Write back the fixed config
                f.attrs['model_config'] = json.dumps(model_config).encode('utf-8')
        
        # Load the fixed model
        try:
            model = load_model(temp_path, compile=False, custom_objects={'DepthwiseConv2D': CompatibleDepthwiseConv2D})
            return model
        except:
            # Last resort: try with safe_mode=False if available (TensorFlow 2.16+)
            try:
                model = load_model(temp_path, compile=False, safe_mode=False, custom_objects={'DepthwiseConv2D': CompatibleDepthwiseConv2D})
                return model
            except:
                # If safe_mode doesn't exist, just use custom_objects
                model = load_model(temp_path, compile=False, custom_objects={'DepthwiseConv2D': CompatibleDepthwiseConv2D})
                return model
    except Exception as e:
        # If all else fails, raise the original error
        raise ValueError(f"Failed to load model: {str(e)}. Please ensure TensorFlow/Keras versions are compatible.")
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass

# Cache models to avoid reloading
_model_cache = {}

def img_predict(path, crop):
    # Validate file exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    
    # Validate file is not empty
    if os.path.getsize(path) == 0:
        raise ValueError(f"Image file is empty: {path}")
    
    # Validate crop exists in our classes
    if crop not in crop_diseases_classes:
        raise ValueError(f"Invalid crop: {crop}. Available crops: {list(crop_diseases_classes.keys())}")
    
    # Load and preprocess the image
    # Use color_mode='rgb' to ensure 3 channels
    data = load_img(path, target_size=(224, 224), color_mode='rgb')
    data = np.asarray(data)
    
    # Ensure the image is the right shape and dtype
    if len(data.shape) == 3:
        data = data.reshape((1, 224, 224, 3))
    elif len(data.shape) == 2:
        # Grayscale image, convert to RGB
        data = np.stack([data] * 3, axis=-1)
        data = data.reshape((1, 224, 224, 3))
    
    # Normalize to [0, 1] range
    data = data.astype('float32') / 255.0
    
    # Load model (use cache to avoid reloading)
    model_path = os.path.join(BASE_DIR, 'models', 'DL_models', f'{crop}_model.h5')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Cache models to improve performance
    if model_path not in _model_cache:
        _model_cache[model_path] = get_model(model_path)
    
    model = _model_cache[model_path]
    
    # Verify model input shape matches our data
    expected_input_shape = model.input_shape
    if expected_input_shape[1:] != (224, 224, 3):
        # Resize if needed (shouldn't happen but handle it)
        from tensorflow.keras.preprocessing.image import img_to_array
        from PIL import Image
        img = Image.open(path)
        img = img.resize((expected_input_shape[1], expected_input_shape[2]))
        data = img_to_array(img)
        data = np.expand_dims(data, axis=0)
        data = data.astype('float32') / 255.0
    
    # Make prediction
    prediction_output = model.predict(data, verbose=0, batch_size=1)
    
    # Handle different model output shapes
    num_classes = len(crop_diseases_classes[crop])
    
    # Convert to numpy array if needed
    if not isinstance(prediction_output, np.ndarray):
        prediction_output = np.array(prediction_output)
    
    # Get the first prediction (batch of 1)
    if prediction_output.ndim > 1:
        pred = prediction_output[0]
    else:
        pred = prediction_output
    
    # Flatten to handle any shape
    pred_flat = pred.flatten()
    
    # For classification models, output is usually probabilities
    # Use argmax to get the class with highest probability
    if len(pred_flat) == num_classes:
        # Output matches number of classes - use argmax
        predicted = int(np.argmax(pred_flat))
    elif len(pred_flat) > num_classes:
        # More outputs than classes (possible with batch dimension) - take first num_classes
        predicted = int(np.argmax(pred_flat[:num_classes]))
    else:
        # Less outputs than expected (binary classification with single output)
        if num_classes == 2:
            # Binary: if output < 0.5, class 0, else class 1
            predicted = int(np.round(pred_flat[0])) if len(pred_flat) == 1 else int(np.argmax(pred_flat))
            predicted = max(0, min(1, predicted))
        else:
            # Multi-class with unexpected output - use clipping
            predicted = int(np.clip(np.round(pred_flat[0]), 0, num_classes - 1))
    
    # Validate prediction is within range
    if predicted < 0 or predicted >= num_classes:
        raise ValueError(f"Prediction index {predicted} out of range for crop {crop} with {num_classes} classes. Prediction output shape: {prediction_output.shape}, flattened: {pred_flat}, max prob: {np.max(pred_flat) if len(pred_flat) > 0 else 'N/A'}")
    
    return predicted

def get_diseases_classes(crop, prediction):
    if crop not in crop_diseases_classes:
        raise ValueError(f"Invalid crop: {crop}")
    
    crop_classes = crop_diseases_classes[crop]
    
    if prediction < 0 or prediction >= len(crop_classes):
        raise ValueError(f"Prediction index {prediction} out of range for crop {crop}. Valid range: 0-{len(crop_classes)-1}")
    
    disease_name = crop_classes[prediction][1].replace("_", " ")
    return disease_name

def get_crop_recommendation(item):
    scaler_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'crop_scaler.pkl')
    model_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'crop_model.pkl')

    with open(scaler_path, 'rb') as f:
        crop_scaler = pickle.load(f)
    with open(model_path, 'rb') as f:
        crop_model = pickle.load(f)

    scaled_item = crop_scaler.transform(np.array(item).reshape(-1, len(item)))
    prediction = crop_model.predict(scaled_item)[0]
    return crops[prediction]

def get_fertilizer_recommendation(num_features, cat_features):
    scaler_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'fertilizer_scaler.pkl')
    model_path = os.path.join(BASE_DIR, 'models', 'ML_models', 'fertilizer_model.pkl')
    
    with open(scaler_path, 'rb') as f:
        fertilizer_scaler = pickle.load(f)
    with open(model_path, 'rb') as f:
        fertilizer_model = pickle.load(f)

    scaled_features = fertilizer_scaler.transform(np.array(num_features).reshape(-1, len(num_features)))
    cat_features = np.array(cat_features).reshape(-1, len(cat_features))
    item = np.concatenate([scaled_features, cat_features], axis=1)
    prediction = fertilizer_model.predict(item)[0]
    return fertilizer_classes[prediction]

crop_diseases_classes = {'strawberry': [(0, 'Leaf_scorch'), (1, 'healthy')],

			   'patato': [(0, 'Early_blight'),
				 (1, 'Late_blight'),
				 (2, 'healthy')],

			   'corn': [(0, 'Cercospora_leaf_spot Gray_leaf_spot'),
				 (1, 'Common_rust_'),
				 (2, 'Northern_Leaf_Blight'),
				 (3, 'healthy')],

			   'apple': [(0, 'Apple_scab'),
				 (1, 'Black_rot'),
				 (2, 'Cedar_apple_rust'),
				 (3, 'healthy')],

			   'cherry': [(0, 'Powdery_mildew'),
				 (1, 'healthy')],

			   'grape': [(0, 'Black_rot'),
				 (1, 'Esca_(Black_Measles)'),
				 (2, 'Leaf_blight_(Isariopsis_Leaf_Spot)'),
				 (3, 'healthy')],

			   'peach': [(0, 'Bacterial_spot'), (1, 'healthy')],

			   'pepper': [(0, 'Bacterial_spot'),
				 (1, 'healthy')],
				
			   'tomato': [(0, 'Bacterial_spot'),
				 (1, 'Early_blight'),
				 (2, 'Late_blight'),
				 (3, 'Leaf_Mold'),
				 (4, 'Septoria_leaf_spot'),
				 (5, 'Spider_mites Two-spotted_spider_mite'),
				 (6, 'Target_Spot'),
				 (7, 'Tomato_Yellow_Leaf_Curl_Virus'),
				 (8, 'Tomato_mosaic_virus'),
				 (9, 'healthy')]}

crop_list = list(crop_diseases_classes.keys())


crops = {'apple': 1, 'banana': 2, 'blackgram': 3, 'chickpea': 4, 'coconut': 5, 'coffee': 6, 'cotton': 7, 'grapes': 8, 'jute': 9, 'kidneybeans': 10, 'lentil': 11, 'maize': 12, 'mango': 13, 'mothbeans': 14, 'mungbean': 15, 'muskmelon': 16, 'orange': 17, 'papaya': 18, 'pigeonpeas': 19, 'pomegranate': 20, 'rice': 21, 'watermelon': 22}

crops = list(crops.keys())

soil_types = ['Black', 'Clayey', 'Loamy', 'Red', 'Sandy']
Crop_types = ['Barley', 'Cotton', 'Ground Nuts', 'Maize', 'Millets', 'Oil seeds', 'Paddy', 'Pulses', 'Sugarcane', 'Tobacco', 'Wheat']

fertilizer_classes = ['10-26-26', '14-35-14', '17-17-17', '20-20', '28-28', 'DAP', 'Urea']
