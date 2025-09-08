# AUTO-ML-AGENT Integration Guide

This guide explains how to run the integrated AUTO-ML-AGENT application with both frontend and backend components.

## Prerequisites

- Node.js (v14 or higher)
- Python (v3.8 or higher)
- npm or yarn
- pip

## Setup

### Environment Configuration

1. Create environment files for both frontend and backend:
   - Copy `.env.example` to `.env` in the project root for frontend configuration
   - Copy `backend/.env.example` to `backend/.env` for backend configuration
   - Update the values in these files as needed

### Backend Setup

1. Navigate to the backend directory:
   ```
   cd backend
   ```

2. Create a virtual environment (optional but recommended):
   ```
   python -m venv venv
   ```

3. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

5. Start the backend server:
   ```
   python main.py
   ```
   The backend will run on http://localhost:8000

### Frontend Setup

1. Navigate to the project root directory

2. Install dependencies:
   ```
   npm install
   ```
   or
   ```
   yarn
   ```

3. Start the development server:
   ```
   npm run dev
   ```
   or
   ```
   yarn dev
   ```
   The frontend will run on http://localhost:5173 (or another port if 5173 is in use)

## Testing the Integration

1. Ensure both backend and frontend servers are running

2. Run the integration test script:
   ```
   node test-integration.js
   ```

3. Check the console output for test results

## Manual Testing

1. Open your browser and navigate to http://localhost:5173

2. Upload a CSV or Excel file on the Upload page

3. View trained models on the Results page

4. Test predictions on the Deployment page

## Troubleshooting

### Environment Variables

If the application isn't connecting properly:
- Ensure you've created `.env` files from the provided `.env.example` files
- Check that `VITE_API_URL` in the frontend `.env` file points to your backend server
- For production, set `PRODUCTION=true` and configure `PRODUCTION_DOMAIN` in the backend `.env` file

### CORS Issues

If you encounter CORS errors:
- Ensure the backend has CORS middleware properly configured in `main.py`
- Check that your frontend origin is included in the allowed origins list
- For local development, the default configuration should work with standard ports

### API Connection Issues

- Check that the API_BASE_URL in `src/lib/api.ts` matches your backend server address (default is http://localhost:8000)
- Verify the backend server is running and accessible

### Model Training Failures

Ensure your CSV/Excel files have proper headers and data formats compatible with PyCaret.

## Next Steps

- Add authentication
- Implement data visualization
- Add support for more ML tasks (image classification, NLP, etc.)
- Deploy to production