import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { toast } from 'sonner'
import { KeyRound, Loader2, LogOut, Save, ShieldCheck, UserCircle } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { userApi } from '../services/api'
import { extractApiError, formatDateTime } from '../utils/formatters'

const profileSchema = z.object({
  full_name: z.string().min(2, 'Full name must be at least 2 characters'),
  email: z.string().email('Enter a valid email address'),
})

const passwordSchema = z
  .object({
    current_password: z.string().min(1, 'Current password is required'),
    new_password: z.string().min(8, 'New password must be at least 8 characters'),
    confirm_password: z.string().min(8, 'Please confirm the new password'),
  })
  .refine((v) => v.new_password === v.confirm_password, {
    message: 'New passwords do not match',
    path: ['confirm_password'],
  })

export default function ProfileSettingsPage({ initialTab = 'profile' }) {
  const { user, updateUser, logout } = useAuth()
  const navigate = useNavigate()
  const [savingProfile, setSavingProfile] = useState(false)
  const [savingPassword, setSavingPassword] = useState(false)

  const profileForm = useForm({
    resolver: zodResolver(profileSchema),
    values: {
      full_name: user?.full_name || '',
      email: user?.email || '',
    },
  })

  const passwordForm = useForm({
    resolver: zodResolver(passwordSchema),
    defaultValues: {
      current_password: '',
      new_password: '',
      confirm_password: '',
    },
  })

  const handleProfileSave = async (values) => {
    setSavingProfile(true)
    try {
      const { data } = await userApi.updateProfile(values)
      updateUser(data)
      toast.success('Profile updated successfully')
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update profile'))
    } finally {
      setSavingProfile(false)
    }
  }

  const handlePasswordSave = async (values) => {
    setSavingPassword(true)
    try {
      await userApi.changePassword({
        current_password: values.current_password,
        new_password: values.new_password,
      })
      passwordForm.reset()
      toast.success('Password changed successfully')
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to change password'))
    } finally {
      setSavingPassword(false)
    }
  }

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="text-2xl font-bold text-[#102A43]">
          {initialTab === 'settings' ? 'Account Settings' : 'Clinician Profile & Settings'}
        </h2>
        <p className="text-sm text-slate-500 mt-0.5">
          Manage your account identity, password security, and active session.
        </p>
      </div>

      {/* Account Overview */}
      <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="w-14 h-14 rounded-2xl bg-[#102A43] text-white flex items-center justify-center text-xl font-bold">
            {user?.full_name?.charAt(0)?.toUpperCase() || 'U'}
          </div>
          <div>
            <h3 className="text-lg font-bold text-[#102A43]">{user?.full_name}</h3>
            <p className="text-sm text-slate-500">{user?.email}</p>
            <p className="text-xs text-slate-400 mt-0.5">
              Account created: {formatDateTime(user?.created_at)}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => {
            logout()
            navigate('/login')
          }}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-rose-200 bg-rose-50 hover:bg-rose-100 text-rose-700 text-xs font-semibold"
        >
          <LogOut className="w-4 h-4" />
          Sign Out
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Edit Profile */}
        <form
          onSubmit={profileForm.handleSubmit(handleProfileSave)}
          className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-4"
        >
          <div className="flex items-center gap-2 text-[#102A43] font-bold">
            <UserCircle className="w-5 h-5 text-[#0D9488]" />
            <h3>Edit Profile</h3>
          </div>

          <div>
            <label className="block text-sm font-medium text-[#102A43] mb-1">Full Name</label>
            <input
              type="text"
              {...profileForm.register('full_name')}
              className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
            {profileForm.formState.errors.full_name && (
              <p className="text-xs text-rose-600 mt-1">
                {profileForm.formState.errors.full_name.message}
              </p>
            )}
          </div>

          <div>
            <label className="block text-sm font-medium text-[#102A43] mb-1">Email Address</label>
            <input
              type="email"
              {...profileForm.register('email')}
              className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
            {profileForm.formState.errors.email && (
              <p className="text-xs text-rose-600 mt-1">
                {profileForm.formState.errors.email.message}
              </p>
            )}
          </div>

          <button
            type="submit"
            disabled={savingProfile}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-sm font-semibold disabled:opacity-60"
          >
            {savingProfile ? <Loader2 className="w-4 h-4 animate-spin" /> : <Save className="w-4 h-4" />}
            Save Changes
          </button>
        </form>

        {/* Change Password */}
        <form
          onSubmit={passwordForm.handleSubmit(handlePasswordSave)}
          className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-4"
        >
          <div className="flex items-center gap-2 text-[#102A43] font-bold">
            <KeyRound className="w-5 h-5 text-[#0D9488]" />
            <h3>Change Password</h3>
          </div>

          <div>
            <label className="block text-sm font-medium text-[#102A43] mb-1">Current Password</label>
            <input
              type="password"
              {...passwordForm.register('current_password')}
              className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
            {passwordForm.formState.errors.current_password && (
              <p className="text-xs text-rose-600 mt-1">
                {passwordForm.formState.errors.current_password.message}
              </p>
            )}
          </div>

          <div>
            <label className="block text-sm font-medium text-[#102A43] mb-1">New Password</label>
            <input
              type="password"
              {...passwordForm.register('new_password')}
              className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
            {passwordForm.formState.errors.new_password && (
              <p className="text-xs text-rose-600 mt-1">
                {passwordForm.formState.errors.new_password.message}
              </p>
            )}
          </div>

          <div>
            <label className="block text-sm font-medium text-[#102A43] mb-1">Confirm New Password</label>
            <input
              type="password"
              {...passwordForm.register('confirm_password')}
              className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
            {passwordForm.formState.errors.confirm_password && (
              <p className="text-xs text-rose-600 mt-1">
                {passwordForm.formState.errors.confirm_password.message}
              </p>
            )}
          </div>

          <button
            type="submit"
            disabled={savingPassword}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#102A43] hover:bg-[#0B1E30] text-white text-sm font-semibold disabled:opacity-60"
          >
            {savingPassword ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <ShieldCheck className="w-4 h-4" />
            )}
            Update Password
          </button>
        </form>
      </div>
    </div>
  )
}
