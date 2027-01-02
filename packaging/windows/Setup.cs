using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

class Setup {
#if UNINSTALL
    const string Expected = "";
#else
    const string Expected = "__MANIFEST_SHA256__";
#endif
    const string Product = "RITSU";
    const string LegacyProduct = "Guitar Tab Refiner";
    static string Hash(Stream stream) { using(var sha=SHA256.Create())return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant(); }
    static string HashFile(string path) { using(var s=File.OpenRead(path))return Hash(s); }
    static Dictionary<string,object> Json(string text) { var j=new JavaScriptSerializer();j.MaxJsonLength=16*1024*1024;return j.Deserialize<Dictionary<string,object>>(text); }
    static string Child(string root,string relative) {
        if(Path.IsPathRooted(relative)||relative.Contains(":")||relative.Split('/','\\').Contains(".."))throw new Exception("Недопустимый путь в установщике");
        string target=Path.GetFullPath(Path.Combine(root,relative.Replace('/',Path.DirectorySeparatorChar)));
        if(!target.StartsWith(Path.GetFullPath(root).TrimEnd('\\')+"\\",StringComparison.OrdinalIgnoreCase))throw new Exception("Путь вне папки приложения");
        for(string parent=Path.GetDirectoryName(target);parent!=null&&parent.Length>=Path.GetFullPath(root).Length;parent=Path.GetDirectoryName(parent))if(Directory.Exists(parent)&&(File.GetAttributes(parent)&FileAttributes.ReparsePoint)!=0)throw new Exception("Ссылка в папке приложения не поддерживается");
        return target;
    }
    static dynamic ShortcutLink(string path) {
        Type shell=Type.GetTypeFromProgID("WScript.Shell");
        return shell.InvokeMember("CreateShortcut",System.Reflection.BindingFlags.InvokeMethod,null,Activator.CreateInstance(shell),new object[]{path});
    }
    static bool OwnShortcut(string path,string target) {
        return File.Exists(path)&&string.Equals((string)ShortcutLink(path).TargetPath,target,StringComparison.OrdinalIgnoreCase);
    }
    static void Shortcut(string path,string target) {
        // Preserve existing shortcuts on upgrade and never replace an unrelated RITSU link.
        string legacy=Path.Combine(Path.GetDirectoryName(path),LegacyProduct+".lnk");
        if(OwnShortcut(legacy,target)) path=legacy;
        else if(File.Exists(path)&&!OwnShortcut(path,target)) return;
        dynamic link=ShortcutLink(path);
        link.TargetPath=target;link.WorkingDirectory=Path.GetDirectoryName(target);link.Description=Product;link.Save();
    }
    // Keep this identity identical to APP_CONTAINER_NAME in windows_sandbox.py.
    const string DecoderProfile = "MirriMmann.GuitarTabRefiner.Media";

    [DllImport("userenv.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    static extern int DeriveAppContainerSidFromAppContainerName(string name, out IntPtr sid);

    [DllImport("advapi32.dll", ExactSpelling = true)]
    static extern IntPtr FreeSid(IntPtr sid);

    static void RequireOrdinaryEntry(string path) {
        if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
            throw new Exception("Ссылка в файлах среды декодера не поддерживается");
    }

    static void GrantDecoderDirectory(string directory, SecurityIdentifier sid, FileSystemRights rights, InheritanceFlags inheritance) {
        RequireOrdinaryEntry(directory);
        var security = Directory.GetAccessControl(directory, AccessControlSections.Access);
        security.AddAccessRule(new FileSystemAccessRule(sid, rights, inheritance, PropagationFlags.None, AccessControlType.Allow));
        Directory.SetAccessControl(directory, security);
    }

    static void ValidateDecoderTree(string directory, HashSet<string> packagedPaths) {
        RequireOrdinaryEntry(directory);
        foreach (string path in Directory.EnumerateFileSystemEntries(directory)) {
            FileAttributes attributes = File.GetAttributes(path);
            if ((attributes & FileAttributes.ReparsePoint) != 0)
                throw new Exception("Ссылка в файлах среды декодера не поддерживается");
            if ((attributes & FileAttributes.Directory) != 0)
                ValidateDecoderTree(path, packagedPaths);
            else if (!packagedPaths.Contains(path))
                throw new Exception("Неожиданный файл в среде декодера");
        }
    }

    static void GrantDecoderRuntime(string root, string staging, IEnumerable<string> packagedFiles) {
        IntPtr sidPointer;
        int status = DeriveAppContainerSidFromAppContainerName(DecoderProfile, out sidPointer);
        if (status != 0 || sidPointer == IntPtr.Zero)
            throw new Exception("Не удалось подготовить защищённую среду декодера (HRESULT " + status.ToString("X8") + ")");
        try {
            var sid = new SecurityIdentifier(sidPointer);
            var packagedPaths = new HashSet<string>(packagedFiles.Select(name => Child(staging, name)), StringComparer.OrdinalIgnoreCase);
            var runtimeTrees = new[] {"runtime/media", "runtime/python", "src/tab_refiner"};
            foreach (string directory in runtimeTrees)
                ValidateDecoderTree(Child(staging, directory), packagedPaths);
            foreach (string directory in new[] {root, Child(root, "versions"), staging, Child(staging, "runtime")})
                GrantDecoderDirectory(directory, sid, FileSystemRights.Traverse | FileSystemRights.ReadAttributes, InheritanceFlags.None);
            // The isolated Python import finder needs to list its src search path.
            GrantDecoderDirectory(Child(staging, "src"), sid, FileSystemRights.ReadAndExecute, InheritanceFlags.None);
            foreach (string directory in runtimeTrees)
                GrantDecoderDirectory(Child(staging, directory), sid, FileSystemRights.ReadAndExecute,
                    InheritanceFlags.ContainerInherit | InheritanceFlags.ObjectInherit);
        } finally { FreeSid(sidPointer); }
    }

    static void Install(string root,bool shortcuts) {
        root=Path.GetFullPath(root);
        if(root.Length<8||Path.GetPathRoot(root)==root)throw new Exception("Выберите отдельную папку приложения");
        Directory.CreateDirectory(root);
        if(Directory.GetFileSystemEntries(root).Length>0&&(!File.Exists(Path.Combine(root,"installation.json"))||(string)Json(File.ReadAllText(Path.Combine(root,"installation.json")))["product"]!="GuitarTabRefiner"))throw new Exception("Выберите пустую папку или существующую установку RITSU (Guitar Tab Refiner)");
        if((File.GetAttributes(root)&FileAttributes.ReparsePoint)!=0)throw new Exception("Ссылка вместо папки установки не поддерживается");
        File.WriteAllText(Path.Combine(root,"installation.json"),"{\"product\":\"GuitarTabRefiner\",\"data_preserved_on_uninstall\":true}");
        string staging=Directory.GetDirectories(root,".install-*").FirstOrDefault(d=>(File.GetAttributes(d)&FileAttributes.ReparsePoint)==0&&File.Exists(Path.Combine(d,".manifest-sha256"))&&File.ReadAllText(Path.Combine(d,".manifest-sha256"))==Expected)??Child(root,".install-"+Guid.NewGuid());
        try {
            using(var file=File.OpenRead(Application.ExecutablePath))using(var zip=new ZipArchive(file,ZipArchiveMode.Read)) {
                var me=zip.GetEntry("release.json");string text;
                using(var s=me.Open())using(var buffer=new MemoryStream()){s.CopyTo(buffer);buffer.Position=0;if(Hash(buffer)!=Expected)throw new Exception("Повреждён установщик: неверная контрольная сумма манифеста");text=Encoding.UTF8.GetString(buffer.ToArray());}
                var manifest=Json(text);string release=(string)manifest["release_id"];
                var files=(Dictionary<string,object>)manifest["files"];
                if(zip.Entries.Count!=files.Count+1||zip.Entries.Count>50000||zip.Entries.Sum(e=>e.Length)>4L*1024*1024*1024)throw new Exception("Неверное содержимое установщика");
                var drive=new DriveInfo(Path.GetPathRoot(root));
                if(drive.AvailableFreeSpace<zip.Entries.Sum(e=>e.Length)+64*1024*1024)throw new Exception("Недостаточно свободного места");
                Directory.CreateDirectory(staging);
                File.WriteAllText(Path.Combine(staging,".manifest-sha256"),Expected);
                foreach(var entry in zip.Entries) {
                    string path=Child(staging,entry.FullName);Directory.CreateDirectory(Path.GetDirectoryName(path));
                    string expectedHash=entry.FullName=="release.json"?Expected:(string)((Dictionary<string,object>)files[entry.FullName])["sha256"];
                    try { RequireOrdinaryEntry(path); } catch (FileNotFoundException) {}
                    if(File.Exists(path)&&new FileInfo(path).Length==entry.Length&&HashFile(path)==expectedHash)continue;
                    string actual;
                    using(var sha=SHA256.Create())using(var src=entry.Open())using(var dst=File.Open(path,FileMode.Create))using(var hashing=new CryptoStream(dst,sha,CryptoStreamMode.Write)){
                        src.CopyTo(hashing);hashing.FlushFinalBlock();actual=BitConverter.ToString(sha.Hash).Replace("-", "").ToLowerInvariant();
                    }
                    if(actual!=expectedHash)throw new Exception("Повреждён файл установщика: "+entry.FullName);
                    if(entry.FullName!="release.json") {
                        if(!files.ContainsKey(entry.FullName))throw new Exception("Неожиданный файл установщика");
                        var expected=(Dictionary<string,object>)files[entry.FullName];
                        if(new FileInfo(path).Length!=Convert.ToInt64(expected["size"]))throw new Exception("Повреждён файл: "+entry.FullName);
                    }
                }
                string destination=Child(root,"versions/"+release);
                if(Directory.Exists(destination))destination+="-repair-"+Guid.NewGuid().ToString("N").Substring(0,8);
                Directory.CreateDirectory(Path.GetDirectoryName(destination));
                GrantDecoderRuntime(root, staging, files.Keys);
                File.Delete(Path.Combine(staging,".manifest-sha256"));
                Directory.Move(staging,destination);
                File.Copy(Path.Combine(destination,"Guitar Tab Refiner.exe"),Path.Combine(root,"Guitar Tab Refiner.exe"),true);
                File.Copy(Path.Combine(destination,"Uninstall.exe"),Path.Combine(root,"Uninstall.exe"),true);
                string pointer=Path.Combine(root,"current.tmp");File.WriteAllText(pointer,"versions/"+Path.GetFileName(destination));
                string current=Path.Combine(root,"current.txt");if(File.Exists(current))File.Replace(pointer,current,null);else File.Move(pointer,current);
                File.WriteAllText(Path.Combine(root,"installation.json"),"{\"product\":\"GuitarTabRefiner\",\"data_preserved_on_uninstall\":true}");
            }
            if(shortcuts) {
                Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),Product+".lnk"),Path.Combine(root,"Guitar Tab Refiner.exe"));
                Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs),Product+".lnk"),Path.Combine(root,"Guitar Tab Refiner.exe"));
                using(var key=Registry.CurrentUser.CreateSubKey(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\GuitarTabRefiner")) {
                    key.SetValue("DisplayIcon",Path.Combine(root,"Guitar Tab Refiner.exe"));
                    key.SetValue("DisplayName",Product+" (Preview)");key.SetValue("DisplayVersion","0.6.0-preview.1");key.SetValue("InstallLocation",root);
                    key.SetValue("UninstallString","\""+Path.Combine(root,"Uninstall.exe")+"\"");key.SetValue("NoModify",1);key.SetValue("NoRepair",1);
                }
            }
        } finally {
            if(Directory.Exists(staging)) {
                if(!Path.GetFullPath(staging).StartsWith(root.TrimEnd('\\')+"\\.install-",StringComparison.OrdinalIgnoreCase))throw new Exception("Неверная папка временных файлов");
                Directory.Delete(staging,true);
            }
        }
    }
    static void Uninstall(string root,bool quiet) {
        root=Path.GetFullPath(root);
        if(!File.Exists(Path.Combine(root,"installation.json"))||(string)Json(File.ReadAllText(Path.Combine(root,"installation.json")))["product"]!="GuitarTabRefiner")throw new Exception("Папка установки не подтверждена");
        if(!quiet&&MessageBox.Show("Удалить файлы приложения? Проекты, записи и журналы останутся в папке данных пользователя.",Product,MessageBoxButtons.OKCancel)!=DialogResult.OK)return;
        string versions=Child(root,"versions");
        if(Directory.Exists(versions))foreach(string directory in Directory.GetDirectories(versions)) {
            if((File.GetAttributes(directory)&FileAttributes.ReparsePoint)!=0)continue;
            string manifest=Path.Combine(directory,"release.json");if(!File.Exists(manifest))continue;
            var files=(Dictionary<string,object>)Json(File.ReadAllText(manifest))["files"];
            foreach(var item in files) {string path=Child(directory,item.Key);if(File.Exists(path)&&HashFile(path)==(string)((Dictionary<string,object>)item.Value)["sha256"])try{File.Delete(path);}catch(IOException){}}
            File.Delete(manifest);
            var parents=new HashSet<string>();foreach(string item in files.Keys){string parent=Path.GetDirectoryName(Child(directory,item));while(parent!=null&&parent.Length>directory.Length){parents.Add(parent);parent=Path.GetDirectoryName(parent);}}
            foreach(string child in parents.OrderByDescending(p=>p.Length))if(Directory.Exists(child)&&(File.GetAttributes(child)&FileAttributes.ReparsePoint)==0&&!Directory.EnumerateFileSystemEntries(child).Any())Directory.Delete(child);
            if(!Directory.EnumerateFileSystemEntries(directory).Any())Directory.Delete(directory);
        }
        // Unknown/modified files and all user data are deliberately retained.
        foreach(string name in new[]{"current.txt","installation.json","Guitar Tab Refiner.exe"})try{File.Delete(Child(root,name));}catch(IOException){}
        using(var key=Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\GuitarTabRefiner"))if(key!=null&&(string)key.GetValue("InstallLocation")==root){key.Close();Registry.CurrentUser.DeleteSubKeyTree(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\GuitarTabRefiner",false);}
        foreach(string folder in new[]{Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),Environment.GetFolderPath(Environment.SpecialFolder.Programs)}) {
            foreach(string title in new[]{Product,LegacyProduct}) {
                string shortcut=Path.Combine(folder,title+".lnk");
                if(OwnShortcut(shortcut,Path.Combine(root,"Guitar Tab Refiner.exe")))File.Delete(shortcut);
            }
        }
        if(!quiet)MessageBox.Show("Приложение удалено. Пользовательские проекты сохранены. Изменённые или занятые файлы могут остаться в папке установки.",Product);
    }
    [STAThread] static void Main(string[] args) {
        Application.EnableVisualStyles();
        bool quiet=args.Contains("--quiet");
        string root=args.FirstOrDefault(s=>s.StartsWith("--dir="));root=root==null?Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","GuitarTabRefiner"):root.Substring(6);
        try {
#if UNINSTALL
            Uninstall(AppDomain.CurrentDomain.BaseDirectory,quiet);return;
#else
            if(quiet){Install(root,!args.Contains("--no-shortcuts"));return;}
            var form=new Form{Icon=System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath),BackColor=System.Drawing.Color.FromArgb(244,242,238),Text=Product+" · установка Preview",Width=640,Height=285,StartPosition=FormStartPosition.CenterScreen,FormBorderStyle=FormBorderStyle.FixedDialog,MaximizeBox=false};
            var label=new Label{Left=22,Top=20,Width=585,Height=58,Text="Локальная установка без Node.js, Python и интернета.\nПрава администратора не нужны. Проекты хранятся отдельно от программы."};
            var folder=new TextBox{Left=22,Top=88,Width=485,Text=root};var browse=new Button{Left=515,Top=85,Width=85,Text="Папка…"};
            browse.Click+=(s,e)=>{using(var dialog=new FolderBrowserDialog()){dialog.SelectedPath=folder.Text;if(dialog.ShowDialog()==DialogResult.OK)folder.Text=dialog.SelectedPath;}};
            var desktop=new CheckBox{Left=22,Top=124,Width=550,Text="Создать ярлыки рабочего стола и меню Пуск",Checked=true};
            var install=new Button{Left=22,Top=172,Width=185,Height=34,Text="Установить"};bool installed=false;
            install.Click+=async(s,e)=>{if(installed){Process.Start(Path.Combine(folder.Text,"Guitar Tab Refiner.exe"));form.Close();return;}string destination=folder.Text;bool createShortcuts=desktop.Checked;install.Enabled=false;browse.Enabled=false;folder.Enabled=false;label.Text="Проверка и распаковка компонентов. Пожалуйста, подождите…";try{await Task.Run(()=>Install(destination,createShortcuts));installed=true;label.Text="Установка завершена. Данные и настройки среды разработки не изменялись.";install.Text="Запустить приложение";}catch(Exception error){MessageBox.Show(error.Message,Product,MessageBoxButtons.OK,MessageBoxIcon.Error);form.Close();}install.Enabled=true;};
            form.Controls.AddRange(new Control[]{label,folder,browse,desktop,install});Application.Run(form);
#endif
        }catch(Exception e){if(quiet){File.WriteAllText(Path.Combine(Path.GetTempPath(),"guitar-tab-refiner-setup-error.txt"),e.ToString());Environment.ExitCode=1;}else MessageBox.Show(e.Message,Product,MessageBoxButtons.OK,MessageBoxIcon.Error);}
    }
}
