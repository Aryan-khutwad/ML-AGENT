/**
 * Integration Test Script for AUTO-ML-AGENT
 * 
 * This script tests the integration between the frontend and backend
 * by simulating API calls and verifying responses.
 */

// Mock API base URL
const API_BASE_URL = 'http://localhost:8000';

// Test data
const testFeatures = {
  feature_1: 0.5,
  feature_2: 1.2,
  feature_3: 'category_a'
};

// Test functions
async function testGetModels() {
  console.log('\n🧪 Testing GET /models endpoint...');
  try {
    const response = await fetch(`${API_BASE_URL}/models`);
    if (!response.ok) {
      throw new Error(`HTTP error! Status: ${response.status}`);
    }
    const data = await response.json();
    console.log('✅ GET /models successful');
    console.log('Models found:', data.models ? data.models.length : 0);
    return data;
  } catch (error) {
    console.error('❌ GET /models failed:', error.message);
    return null;
  }
}

async function testPredict(modelName) {
  console.log(`\n🧪 Testing POST /predict endpoint with model: ${modelName}...`);
  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model_name: modelName,
        features: testFeatures,
      }),
    });
    
    if (!response.ok) {
      throw new Error(`HTTP error! Status: ${response.status}`);
    }
    
    const data = await response.json();
    console.log('✅ POST /predict successful');
    console.log('Prediction:', data.prediction);
    return data;
  } catch (error) {
    console.error('❌ POST /predict failed:', error.message);
    return null;
  }
}

// Main test function
async function runIntegrationTests() {
  console.log('🚀 Starting integration tests for AUTO-ML-AGENT');
  console.log('API URL:', API_BASE_URL);
  
  // Test 1: Get models
  const modelsData = await testGetModels();
  
  // Test 2: Make prediction with first model (if available)
  if (modelsData && modelsData.models && modelsData.models.length > 0) {
    const firstModel = modelsData.models[0].name;
    await testPredict(firstModel);
  } else {
    console.log('\n⚠️ Skipping prediction test - no models available');
  }
  
  console.log('\n🏁 Integration tests completed');
}

// Run the tests
runIntegrationTests().catch(error => {
  console.error('❌ Test execution failed:', error);
});