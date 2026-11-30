# Windows 會保留 Job 與子孫程序的關聯，直到整棵程序樹結束。
if (-not ('DenseX.GpuLockJob' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace DenseX {
    public static class GpuLockJob {
        [StructLayout(LayoutKind.Sequential)]
        private struct Accounting {
            public long UserTime, KernelTime, PeriodUserTime, PeriodKernelTime;
            public uint PageFaults, TotalProcesses, ActiveProcesses, TerminatedProcesses;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObject(IntPtr attributes, string name);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr OpenJobObject(uint access, bool inherit, string name);
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool QueryInformationJobObject(
            IntPtr job, int infoClass, out Accounting info, int length, IntPtr returnedLength);
        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr handle);

        public static IntPtr Attach(string name, int pid) {
            IntPtr job = CreateJobObject(IntPtr.Zero, name);
            if (job == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
            try {
                using (Process process = Process.GetProcessById(pid)) {
                    if (!AssignProcessToJobObject(job, process.Handle))
                        throw new Win32Exception(Marshal.GetLastWin32Error());
                }
            } catch {
                CloseHandle(job);
                throw;
            }
            return job;
        }

        public static long ActiveProcesses(string name) {
            const uint JOB_OBJECT_QUERY = 0x0004;
            const int ERROR_FILE_NOT_FOUND = 2;
            const int JobObjectBasicAccountingInformation = 1;
            IntPtr job = OpenJobObject(JOB_OBJECT_QUERY, false, name);
            if (job == IntPtr.Zero) {
                int error = Marshal.GetLastWin32Error();
                // 無法再開啟名稱，不代表程序樹已結束。
                if (error == ERROR_FILE_NOT_FOUND) return -1;
                throw new Win32Exception(error);
            }
            try {
                Accounting info;
                if (!QueryInformationJobObject(job, JobObjectBasicAccountingInformation,
                    out info, Marshal.SizeOf<Accounting>(), IntPtr.Zero))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                return info.ActiveProcesses;
            } finally {
                CloseHandle(job);
            }
        }
    }
}
'@
}
