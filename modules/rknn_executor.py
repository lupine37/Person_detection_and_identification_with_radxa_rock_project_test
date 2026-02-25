from rknnlite.api import RKNNLite as RKNN
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RKNN_model_container():
    def __init__(self, model_path, target='rk3588', device_id=None) -> None:
        self.rknn = RKNN()  # Create instance of RKNN

        # Direct Load RKNN Model
        ret = self.rknn.load_rknn(path=model_path)  # Added 'path=' keyword argument
        if ret != 0:
            raise RuntimeError(f"Failed to load RKNN model, error code: {ret}")
            
        ret = self.rknn.init_runtime()
        if ret != 0:
            raise RuntimeError(f"Failed to init runtime, error code: {ret}")

    def run(self, inputs):
        if self.rknn is None:
            print("Error: rknn has been released")
            return []
        
        if isinstance(inputs, list) or isinstance(inputs, tuple):
            pass
        else:
            inputs = [inputs]

        # Validate input dimensions and add error handling
        processed_input = []
        for i, input_data in enumerate(inputs):
            if input_data is None:
                print(f"Error: input {i} is None")
                return None

            # Convert to numpy array if its not already
            if not isinstance(input_data, np.ndarray):
                input_data = np.array(input_data)

            # Ensure 4D input for typical CNN model (batch, channel, height, width)
            if len(input_data.shape) == 3:
                # Add batch dimension if missing
                input_data = np.expand_dims(input_data, axis=0)
                print(f"Added batch dimension to input {i}: {input_data.shape}")
            elif len(input_data.shape) != 4:
                print(f"WARNING: Unusual input shape for input {i} : {input_data.shape}")

            processed_input.append(input_data)

        try:
            result = self.rknn.inference(inputs=inputs)
            if result is None:
                print("Error: RKNN inference return None")
            return result
        except Exception as e:
            print(f"Error: RKNN inference failed: {str(e)}")
            return None
    
    def get_model_info(self, inputs, outputs):
        try:
            if outputs:
                logger.info("\nModel Structure Information: ")
                logger.info(f"Input shape: {inputs.shape}")
                logger.info("\nOutput shapes:")
                for i, output in enumerate(outputs):
                    logger.info(f"Output {i}: {output.shape}")
                    logger.info(f"Output {i} type: {output.dtype}")
            

        except Exception as e:
            raise RuntimeError(f"Failed to initialize model: {str(e)}")
    
    def release(self):
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None