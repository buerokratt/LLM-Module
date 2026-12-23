import { AxiosError } from 'axios';

const LOGIN_LINK = import.meta.env.REACT_APP_CUSTOMER_SERVICE_LOGIN;

export const redirectToLoginIfUnauthorized = (error: AxiosError) => {
  if (error.response?.status === 401 && LOGIN_LINK) {
    window.location.href = LOGIN_LINK;
  }
};
