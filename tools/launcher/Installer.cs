// Windows' .NET Framework is used only to unpack our own checked resource and
// launch the isolated bootstrap. The installed desktop has no CLR dependency.
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Forms;

internal static class Installer {
    private const string Product = "LP-LatentPilot";
    private static bool english = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName != "zh";
    private static string Text(string zh, string en) { return english ? en : zh; }

    private static void Log(Stream stream, string message) {
        byte[] bytes = Encoding.UTF8.GetBytes(message);
        stream.Write(bytes, 0, bytes.Length);
        stream.Flush();
    }

    private static string Quote(string s) {
        var command = new StringBuilder("\"");
        int count = 0;
        foreach (char ch in s) {
            if (ch == '\\') { count++; continue; }
            if (ch == '"') command.Append('\\', count * 2 + 1);
            else command.Append('\\', count);
            count = 0;
            command.Append(ch);
        }
        return command.Append('\\', count * 2).Append('"').ToString();
    }

    private static void Extract(string root, ProgressBar progress) {
        using (var data = Assembly.GetExecutingAssembly().GetManifestResourceStream("suite.zip")) {
            using (var sha = SHA256.Create()) {
                if (BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "") != Payload.SHA256)
                    throw new InvalidDataException(Text("安装内容校验失败，请重新获取完整的安装文件。",
                        "Setup verification failed. Obtain a complete installer and try again."));
            }
            data.Position = 0;
            string prefix = root + Path.DirectorySeparatorChar;
            using (var archive = new ZipArchive(data, ZipArchiveMode.Read, true, Encoding.UTF8)) {
                progress.Maximum = archive.Entries.Count;
                int count = 0;
                foreach (var item in archive.Entries) {
                    string name = item.FullName;
                    string dest = Path.GetFullPath(Path.Combine(root, name));
                    if (!name.StartsWith(Product + "/", StringComparison.Ordinal) ||
                        name.Contains("\\") || name.Contains(":") || name.Contains("../") ||
                        !dest.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException(Text("安装路径无效。", "Invalid installation path."));
                    Directory.CreateDirectory(Path.GetDirectoryName(dest));
                    using (var source = item.Open())
                    using (var file = new FileStream(dest, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                        source.CopyTo(file);
                        if (file.Length != item.Length) throw new InvalidDataException(
                            Text("安装文件长度不符。", "Unexpected installation file size."));
                    }
                    if ((++count % 40) == 0) {
                        progress.Value = count;
                        if (progress.Visible) Application.DoEvents();
                    }
                }
            }
        }
    }

    [STAThread]
    private static int Main(string[] args) {
        bool graphical = true;
        for (int i = 0; i < args.Length; i++) {
            string value = args[i] == "--lang" && i + 1 < args.Length ? args[++i] :
                args[i].StartsWith("--lang=", StringComparison.Ordinal) ? args[i].Substring(7) : "";
            if (value == "en" || value == "zh-CN") english = value == "en";
            else graphical = false;
        }
        string temp = Path.GetFullPath(Path.GetTempPath());
        string work = Path.Combine(temp, "LP-Install-" + Guid.NewGuid().ToString("N"));
        bool owned = false;
        try {
            Application.EnableVisualStyles();
            Directory.CreateDirectory(work);
            owned = true;
            using (var notice = new Form()) {
                notice.Text = Text("LP-LatentPilot · 正在准备安装", "LP-LatentPilot · Preparing setup");
                notice.StartPosition = FormStartPosition.CenterScreen;
                notice.ClientSize = new System.Drawing.Size(380, 44);
                notice.FormBorderStyle = FormBorderStyle.FixedDialog;
                notice.ControlBox = false;
                var progress = new ProgressBar { Left = 16, Top = 14, Width = 348, Height = 14 };
                notice.Controls.Add(progress);
                if (graphical) notice.Show();
                Extract(work, progress);
            }
            string app = Path.Combine(work, Product);
            string script = Path.Combine(app, "tools", "setup.py");
            var command = new StringBuilder("-I -B -X utf8 " + Quote(script) + " --package " +
                Quote(Assembly.GetExecutingAssembly().Location));
            foreach (string arg in args) command.Append(' ').Append(Quote(arg));
            var start = new ProcessStartInfo(Path.Combine(app, @"local\installer\python\python.exe"),
                command.ToString()) {
                WorkingDirectory = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location),
                CreateNoWindow = true, UseShellExecute = false,
                RedirectStandardError = true, RedirectStandardOutput = true,
                StandardErrorEncoding = Encoding.UTF8, StandardOutputEncoding = Encoding.UTF8
            };
            foreach (string variable in new[] {"TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH", "PYTHONHOME", "PYTHONPATH"})
                start.EnvironmentVariables.Remove(variable);
            using (var process = Process.Start(start)) {
                var output = process.StandardOutput.ReadToEndAsync();
                // CLI deployments can take a while. Forward progress as it arrives even if
                // the calling terminal has redirected the two output streams independently.
                string error = "";
                if (!graphical) {
                    var sink = Console.OpenStandardError();
                    string line;
                    while ((line = process.StandardError.ReadLine()) != null) {
                        try { Log(sink, line + "\n"); }
                        catch (IOException) { sink = Stream.Null; }
                    }
                } else {
                    error = process.StandardError.ReadToEnd();
                }
                process.WaitForExit();
                if (!graphical) {
                    Log(Console.OpenStandardOutput(), output.Result);
                } else if (process.ExitCode != 0)
                    MessageBox.Show(error, Product, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return process.ExitCode;
            }
        } catch (Exception ex) {
            if (graphical)
                MessageBox.Show(ex.Message, Product, MessageBoxButtons.OK, MessageBoxIcon.Error);
            else Log(Console.OpenStandardError(), ex.Message + "\n");
            return 1;
        } finally {
            // Only remove this invocation's private extraction, never the chosen installation.
            try {
                var dir = new DirectoryInfo(work);
                if (owned && dir.Exists && String.Equals(dir.Parent.FullName.TrimEnd('\\'), temp.TrimEnd('\\'),
                        StringComparison.OrdinalIgnoreCase) &&
                    (dir.Attributes & FileAttributes.ReparsePoint) == 0)
                    dir.Delete(true);
            } catch (IOException) {} catch (UnauthorizedAccessException) {}
        }
    }
}
