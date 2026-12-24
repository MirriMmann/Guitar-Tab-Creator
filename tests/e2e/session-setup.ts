import { request, type FullConfig } from '@playwright/test';

export default async function setup(config:FullConfig){
  const baseURL=config.projects[0].use.baseURL!;
  const context=await request.newContext({baseURL});
  try{
    const response=await context.post('/api/v1/session-ticket',{
      headers:{Authorization:'Bearer '+process.env.TAB_REFINER_TEST_SESSION},maxRedirects:0,
    });
    if(!response.ok())throw new Error('Could not get a test session ticket');
    const {ticket}=await response.json();
    const paired=await context.post('/api/v1/session',{
      headers:{Origin:baseURL,'X-Tab-Refiner-Ticket':ticket},maxRedirects:0,
    });
    if(paired.status()!==204)throw new Error('Could not pair the test browser');
    const path=config.projects[0].use.storageState;
    if(typeof path!=='string')throw new Error('Missing isolated browser storage path');
    await context.storageState({path});
  }finally{
    await context.dispose();
  }
}
