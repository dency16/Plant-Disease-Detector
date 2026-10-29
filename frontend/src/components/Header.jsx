import React from 'react';
import { Leaf, Activity } from 'lucide-react';

export default function Header({ isConnected }) {
  return (
    <header className="app-header">
      <div className="header-container">
        <div className="logo-group">
          <div className="logo-icon">
            <Leaf size={26} color="#ffffff" />
          </div>
          <div>
            <h1>FloraGuard</h1>
            <p className="subtitle">AI-Powered Plant Disease Diagnostic System</p>
          </div>
        </div>

        <div className="status-badge" title={isConnected ? 'Backend API Connected' : 'Backend Disconnected'}>
          <Activity size={16} color={isConnected ? '#16a34a' : '#dc2626'} />
          <span className={isConnected ? 'status-online' : 'status-offline'}>
            {isConnected ? 'API Ready' : 'API Offline'}
          </span>
        </div>
      </div>
    </header>
  );
}

