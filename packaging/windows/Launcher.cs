using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Collections.Generic;
using System.Windows.Forms;

class Launcher : Form {
    string root,data,url,token,sessionPath;Process controller;Mutex singleton;
    Label status=new Label{Left=24,Top=65,Width=515,Height=55,Text="Запуск локального сервера…"};
    Button open=new Button{Left=24,Top=135,Width=245,Height=36,Text="Открыть рабочее место",Enabled=false};
    Button folder=new Button{Left=285,Top=135,Width=245,Height=36,Text="Проекты и журналы"};
    Button stop=new Button{Left=24,Top=188,Width=245,Height=34,Text="Завершить приложение",Enabled=false};
    bool stopping=false,closed=false,starting=true;
    static Dictionary<string,object> Json(string value){return new JavaScriptSerializer().Deserialize<Dictionary<string,object>>(value);}
    string Fetch(string address,string method="GET"){
        var request=(HttpWebRequest)WebRequest.Create(address);request.Proxy=null;request.AllowAutoRedirect=false;request.Timeout=2500;request.Method=method;
        if(method=="POST"){request.Headers["Origin"]=url;request.Headers["Authorization"]="Bearer "+token;request.ContentLength=0;}
        using(var response=request.GetResponse())using(var reader=new StreamReader(response.GetResponseStream()))return reader.ReadToEnd();
    }
    bool Existing(){
        if(!File.Exists(sessionPath))return false;
        try{var saved=Json(File.ReadAllText(sessionPath));string address=(string)saved["url"];Uri uri=new Uri(address);
            if(uri.Host!="127.0.0.1"||uri.Scheme!="http"||uri.UserInfo!=""||uri.GetLeftPart(UriPartial.Authority)!=address)return false;
            var health=Json(Fetch(address+"/health"));
            if((string)health["application"]!="Guitar Tab Refiner"||!saved.ContainsKey("data_key")||(string)health["data_key"]!=(string)saved["data_key"])return false;
            url=address;token=(string)saved["token"];return true;
        }catch(Exception){return false;}
    }
    ProcessStartInfo PythonLauncher(string executable,string args){
        var start=new ProcessStartInfo(Path.Combine(root,"runtime","python",executable),"-I -B -X utf8 \""+Path.Combine(root,"launcher.py")+"\" "+args);
        start.UseShellExecute=false;start.CreateNoWindow=true;start.WorkingDirectory=root;
        start.EnvironmentVariables["TAB_REFINER_DATA"]=data;start.EnvironmentVariables["PYTHONUTF8"]="1";
        return start;
    }
    string ReadSessionPath(){
        var start=PythonLauncher("python.exe","--session-path");
        start.RedirectStandardOutput=true;start.StandardOutputEncoding=Encoding.UTF8;
        using(var process=Process.Start(start)){
            if(!process.WaitForExit(5000)){process.Kill();throw new Exception("Не удалось прочитать настройки локальной сессии");}
            string path=process.StandardOutput.ReadToEnd().Trim();
            if(process.ExitCode!=0||!Path.IsPathRooted(path))throw new Exception("Локальная сессия недоступна");
            return path;
        }
    }
    async Task OpenWorkspace(){
        try{
            string ticket=await Task.Run(()=>(string)Json(Fetch(url+"/api/v1/session-ticket","POST"))["ticket"]);
            Process.Start(url+"/#session="+Uri.EscapeDataString(ticket));
        }catch(Exception){status.Text="Не удалось открыть рабочее место. Повторите запуск приложения.";}
    }
    Launcher(string appRoot,string projectData,Mutex mutex){
        root=appRoot;data=projectData;singleton=mutex;Text="RITSU";Width=575;Height=285;
        FormBorderStyle=FormBorderStyle.FixedDialog;MaximizeBox=false;StartPosition=FormStartPosition.CenterScreen;
        Icon=System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor=System.Drawing.Color.FromArgb(244,242,238);
        ForeColor=System.Drawing.Color.FromArgb(25,25,29);
        Controls.Add(new PictureBox{Left=24,Top=22,Width=32,Height=32,Image=Icon.ToBitmap()});
        Controls.Add(new Label{Left=66,Top=20,Width=460,Height=35,Text="RITSU",Font=new System.Drawing.Font("Segoe UI",18,System.Drawing.FontStyle.Bold)});
        Controls.AddRange(new Control[]{status,open,folder,stop});
        open.Click+=async(s,e)=>await OpenWorkspace();folder.Click+=(s,e)=>Process.Start(Directory.GetParent(data).FullName);
        stop.Click+=(s,e)=>Close();Shown+=async(s,e)=>await StartService();
        FormClosing+=async(s,e)=>{if(closed)return;e.Cancel=true;if(starting||stopping)return;stopping=true;stop.Enabled=false;open.Enabled=false;status.Text="Завершение задач и сохранение…";
            try{await Task.Run(()=>{if(url!=null){try{Fetch(url+"/api/v1/shutdown","POST");}catch(WebException){if(controller!=null&&!controller.HasExited)throw;}}
                    if(controller!=null&&!controller.WaitForExit(10000))throw new Exception("Завершение ещё идёт. Подождите и повторите");});closed=true;Close();}
            catch(Exception error){status.Text=error.Message;stop.Enabled=true;stopping=false;}};
    }
    async Task StartService(){
        try{await Task.Run(()=>{
            Directory.CreateDirectory(data);sessionPath=ReadSessionPath();if(Existing())return;
            string descriptor=Path.Combine(Directory.GetParent(data).FullName,"smoke-session.json");if(File.Exists(descriptor))File.Delete(descriptor);
            controller=Process.Start(PythonLauncher("pythonw.exe","--headless --no-browser"));
            for(int i=0;i<300;i++){if(Existing())return;if(controller.HasExited){string error=Path.Combine(Directory.GetParent(data).FullName,"launcher-error.txt");throw new Exception(File.Exists(error)?File.ReadAllText(error):"Сервер не запустился. Проверьте журнал приложения");}Thread.Sleep(100);}
            throw new Exception("Сервер запускается дольше обычного. Журнал находится рядом с проектами");});
            status.Text="Рабочее место открывается в браузере.\nЗаписи остаются на этом компьютере.";open.Enabled=true;await OpenWorkspace();
        }catch(Exception error){status.Text=error.Message;MessageBox.Show(error.Message,"RITSU",MessageBoxButtons.OK,MessageBoxIcon.Error);}
        finally{starting=false;stop.Enabled=true;}
    }
    protected override void Dispose(bool disposing){if(disposing){if(controller!=null)controller.Dispose();if(singleton!=null){singleton.ReleaseMutex();singleton.Dispose();singleton=null;}}base.Dispose(disposing);}
    [STAThread] static void Main(){
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        try{string root=AppDomain.CurrentDomain.BaseDirectory;string pointer=Path.Combine(root,"current.txt");if(File.Exists(pointer)){
                string selected=Path.GetFullPath(Path.Combine(root,File.ReadAllText(pointer).Trim()));if(!selected.StartsWith(Path.Combine(root,"versions")+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new Exception("Неверная версия приложения");root=selected;}
            string data=Path.GetFullPath(Environment.GetEnvironmentVariable("TAB_REFINER_DATA")??Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"GuitarTabRefiner","data","projects"));
            string key;using(var sha=SHA256.Create())key=BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(data.ToUpperInvariant()))).Replace("-","");
            bool created;var mutex=new Mutex(true,"Local\\GuitarTabRefiner-UI-"+key,out created);
            if(!created){mutex.Dispose();MessageBox.Show("Окно управления уже открыто. Используйте его кнопку «Открыть рабочее место».","RITSU");return;}
            Application.Run(new Launcher(root,data,mutex));
        }catch(Exception error){MessageBox.Show(error.Message,"RITSU",MessageBoxButtons.OK,MessageBoxIcon.Error);}
    }
}
