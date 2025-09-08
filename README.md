# AUTO-ML-AGENT

AUTO-ML-AGENT is an automated machine learning platform that allows users to train and deploy machine learning models using a simple web interface. The platform integrates a React frontend with a FastAPI backend to provide a seamless experience for users.

## Features

- **File Upload**: Support for CSV, Excel, and JSON files
- **Automated Model Training**: Train machine learning models with minimal configuration
- **Dynamic Model Selection**: Choose specific models or let the system select the best one
- **Model Comparison**: Compare different models and select the best one
- **Model Deployment**: Deploy models as API endpoints for predictions
- **Interactive UI**: User-friendly interface for all operations

## Project Structure

```
AUTO-ML-AGENT/
├── backend/               # FastAPI backend
│   ├── agents/           # ML agent implementation
│   ├── utils/            # Utility functions
│   ├── main.py           # Main FastAPI application
│   └── requirements.txt  # Python dependencies
├── src/                  # React frontend
│   ├── components/       # UI components
│   ├── lib/              # Utility libraries
│   ├── pages/            # Page components
│   └── App.tsx           # Main application component
├── .env.example          # Example environment variables
└── INTEGRATION.md        # Integration guide
```

## Getting Started

See [INTEGRATION.md](INTEGRATION.md) for detailed setup and integration instructions.

### Quick Start

1. Clone the repository
2. Set up environment variables (copy `.env.example` to `.env`)
3. Start the backend server
4. Start the frontend development server
5. Access the application at http://localhost:5173
## Technologies Used

### Frontend
- React
- TypeScript
- Tailwind CSS
- Shadcn UI

### Backend
- FastAPI
- PyCaret
- Pandas
- LLama-index

## Environment Configuration

The application uses environment variables for configuration. Example files are provided:

- `.env.example` - Frontend configuration
- `backend/.env.example` - Backend configuration

Copy these files to `.env` and `backend/.env` respectively and update the values as needed.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.


- Tailwind CSS

## How can I deploy this project?

Simply open [Lovable](https://lovable.dev/projects/2193507e-9459-42c9-a1db-f42316bad72c) and click on Share -> Publish.

## Can I connect a custom domain to my Lovable project?

Yes, you can!

To connect a domain, navigate to Project > Settings > Domains and click Connect Domain.

Read more here: [Setting up a custom domain](https://docs.lovable.dev/tips-tricks/custom-domain#step-by-step-guide)
