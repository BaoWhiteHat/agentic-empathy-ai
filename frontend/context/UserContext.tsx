// context/UserContext.tsx
'use client';
import { API_URL } from '../lib/api';
import { createContext, useContext, useState, useEffect } from 'react';

const UserContext = createContext<{ userId: string; setUserId: (id: string) => void }>({
  userId: '',
  setUserId: () => {},
});

export const UserProvider = ({ children }: { children: React.ReactNode }) => {
  const [userId, setUserId] = useState('');

  useEffect(() => {
    // Only the server-issued HttpOnly session authenticates a returning user.
    fetch(`${API_URL}/auth/me`, { credentials: 'include' })
      .then((response) => response.ok ? response.json() : null)
      .then((session) => { if (session?.user_id) setUserId(session.user_id); })
      .catch(() => {});
  }, []);

  const handleSetUserId = (id: string) => { setUserId(id); };

  return (
    <UserContext.Provider value={{ userId, setUserId: handleSetUserId }}>
      {children}
    </UserContext.Provider>
  );
};

export const useUser = () => useContext(UserContext);
