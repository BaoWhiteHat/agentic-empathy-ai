'use client';
// components/SoulMateApp.tsx — the single app shell (port of design app.jsx).
// Sidebar + internal screen routing + onboarding gate. Personalisation now lives
// in TweaksContext (CSS vars applied there); screens read it directly.
import { API_URL } from '../lib/api';
import React, { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { useUser } from '../context/UserContext';
import { useOcean } from '../hooks/useOcean';
import { useTweaks } from '../context/TweaksContext';
import { MobileNavigation, Sidebar } from './Sidebar';
import { OnboardingShell } from './screens/Onboarding';
import { TodayScreen, MoodCheckIn } from './screens/Today';
import { CompanionScreen } from './screens/Companion';
import { ReflectionsScreen } from './screens/Reflections';
import { InsightScreen } from './screens/Insight';
import { SettingsScreen } from './screens/Settings';
import { SafetyScreen, type CrisisSupportSession } from './screens/Safety';
import { MemoryScreen } from './screens/Memory';
import { seedDemoMoods } from '../lib/seedMoods';
import { clearMoodEntries } from '../lib/moods';
import { clearStoredChatHistory } from '../hooks/useChat';

export type ScreenId = 'today' | 'companion' | 'reflections' | 'insights' | 'settings' | 'safety' | 'memory';

const SCREEN_VERSION = 1;
const SCREEN_IDS: ScreenId[] = ['today', 'companion', 'reflections', 'insights', 'settings', 'safety', 'memory'];

const lastScreenKeyFor = (userId: string) => `soulmate_last_screen_v${SCREEN_VERSION}_${userId}`;
const isValidScreen = (value: unknown): value is ScreenId =>
  typeof value === 'string' && SCREEN_IDS.includes(value as ScreenId);

const subscribeToHydration = () => () => {};
const clientSnapshot = () => true;
const serverSnapshot = () => false;

function loadSavedScreen(userId: string): ScreenId {
  if (!userId || typeof window === 'undefined') return 'today';
  try {
    const stored = window.localStorage.getItem(lastScreenKeyFor(userId));
    if (isValidScreen(stored)) return stored;
  } catch { /* storage is optional */ }
  return 'today';
}

interface SafetyOverlayState {
  id: number;
  crisisSupport?: CrisisSupportSession;
}

export function SoulMateApp() {
  const { userId, setUserId } = useUser();
  const { tweaks, set } = useTweaks();
  const mounted = useSyncExternalStore(subscribeToHydration, clientSnapshot, serverSnapshot);
  const [pendingName, setPendingName] = useState('');
  const [token, setToken] = useState('');
  const [authError, setAuthError] = useState('');
  const [navigation, setNavigation] = useState<{ owner: string; screen: ScreenId } | null>(null);
  const screen = navigation?.owner === userId ? navigation.screen : loadSavedScreen(userId);
  const [todayMood, setTodayMood] = useState<string | null>(null);
  const [moodOpen, setMoodOpen] = useState(false);
  const [safetyOverlay, setSafetyOverlay] = useState<SafetyOverlayState | null>(null);
  const safetyOverlayIdRef = useRef(0);

  const { ocean, narrative, loaded: oceanLoaded, error: oceanError } = useOcean(userId);

  // Seed demo mood data once userId is known. Keyed on userId so it fires when
  // it transitions from '' to the real value, not just on the empty-string mount.
  useEffect(() => {
    if (userId) seedDemoMoods(userId);
  }, [userId]);

  const completeOnboarding = (name: string) => { setPendingName(name); };
  const signIn = async () => {
    try {
      const response = await fetch(`${API_URL}/auth/login`, {
        method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: pendingName, token }),
      });
      if (!response.ok) throw new Error('Sign-in failed. Check the user ID and access token.');
      setToken(''); setAuthError(''); setNavigation(null); setUserId(pendingName);
    } catch (error) { setAuthError(error instanceof Error ? error.message : 'Could not sign in.'); }
  };
  const toggleTheme = () => set('darkMode', !tweaks.darkMode);
  const openSafetyOverlay = useCallback((crisisSupport?: CrisisSupportSession) => {
    safetyOverlayIdRef.current += 1;
    setSafetyOverlay({ id: safetyOverlayIdRef.current, crisisSupport });
  }, []);
  const navigate = useCallback((nextScreen: ScreenId) => {
    setSafetyOverlay(null);
    setNavigation({ owner: userId, screen: nextScreen });
    try {
      if (userId) window.localStorage.setItem(lastScreenKeyFor(userId), nextScreen);
    } catch { /* keep navigation in memory */ }
  }, [userId]);
  const logout = async () => {
    try {
      const response = await fetch(`${API_URL}/auth/logout`, { method: 'POST', credentials: 'include' });
      if (!response.ok) throw new Error('The server could not close this session.');
      clearStoredChatHistory(userId);
      clearMoodEntries(userId);
      setNavigation(null);
      setUserId('');
    } catch {
      setAuthError('Could not close the session. Please retry before leaving this device.');
    }
  };

  // Avoid hydration mismatch: wait until we know the persisted userId.
  if (!mounted) return null;

  if (!userId && pendingName) {
    return <div className="onboarding-shell"><div className="onboarding-column"><div className="onboarding-card card">
      <h1>Sign in</h1><p>Account: {pendingName}</p>
      <label>Access token <input type="password" value={token} onChange={event => setToken(event.target.value)} /></label>
      {authError && <p role="alert">{authError}</p>}
      <button onClick={signIn}>Sign in</button><button onClick={() => setPendingName('')}>Back</button>
    </div></div></div>;
  }
  if (!userId) {
    return (
      <div style={{ height: '100%', overflowY: 'auto' }} className="no-scrollbar">
        <OnboardingShell style="guided" onComplete={completeOnboarding} />
      </div>
    );
  }

  const renderScreen = () => {
    switch (screen) {
      case 'today': return <TodayScreen name={userId} todayMood={todayMood} ocean={ocean} narrative={narrative} oceanLoaded={oceanLoaded} oceanError={oceanError} onNavigate={navigate} onCheckIn={() => setMoodOpen(true)} />;
      case 'companion': return <CompanionScreen name={userId} onExit={() => navigate('today')} onOpenSafety={openSafetyOverlay} />;
      case 'reflections': return <ReflectionsScreen />;
      case 'insights': return <InsightScreen ocean={ocean} narrative={narrative} loaded={oceanLoaded} error={oceanError} />;
      case 'settings': return <SettingsScreen name={userId} onConsentReview={() => navigate('memory')} onOpenSafety={() => navigate('safety')} onLogout={logout} />;
      case 'safety': return <SafetyScreen onBack={() => navigate('settings')} />;
      case 'memory': return <MemoryScreen />;
      default: return null;
    }
  };

  return (
    <>
      <div className={tweaks.focusMode ? 'app-shell focus-mode' : 'app-shell'} style={{ display: 'flex', height: '100%', background: 'radial-gradient(120% 90% at 100% 0%, var(--bg-tint), var(--bg))' }}>
        <Sidebar screen={safetyOverlay ? 'safety' : screen} onNavigate={navigate} ocean={ocean} dark={tweaks.darkMode} onToggleTheme={toggleTheme} name={userId} onOpenSettings={() => navigate('settings')} />
        <main className="app-main" style={{ flex: 1, minWidth: 0, position: 'relative', zIndex: 1 }}>
          {authError && <p role="alert" style={{ margin: 0, padding: '10px 18px', color: 'var(--ink)' }}>{authError}</p>}
          <div aria-hidden={safetyOverlay ? true : undefined} style={{ height: '100%', visibility: safetyOverlay ? 'hidden' : 'visible' }}>
            {renderScreen()}
          </div>
          {safetyOverlay && (
            <div style={{ position: 'absolute', inset: 0, zIndex: 120, background: 'var(--bg)' }}>
              <SafetyScreen key={safetyOverlay.id} onBack={() => setSafetyOverlay(null)} crisisSupport={safetyOverlay.crisisSupport} />
            </div>
          )}
        </main>
        <MobileNavigation screen={safetyOverlay ? 'safety' : screen} onNavigate={navigate} onOpenSettings={() => navigate('settings')} />
      </div>
      {moodOpen && (
        <MoodCheckIn userId={userId} style="weather" onClose={() => setMoodOpen(false)} onComplete={(id, nextAction) => {
          // The mood check-in modal now persists the entry (mood + note) to
          // localStorage itself; here we only reflect it in-session and navigate.
          setTodayMood(id);
          setMoodOpen(false);
          if (nextAction === 'talk') navigate('companion');
        }} />
      )}
    </>
  );
}

export default SoulMateApp;
