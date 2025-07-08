library(data.table)
library(ggplot2)

# get list of good participants from summary data
dat_summary <- fread('fluency_clean_20191031.csv')
dat_summary <- dat_summary[rt!=-99]                    # participant forgot to hit enter
dat_summary <- dat_summary[num_items_listed>=5]        # keep only lists with at least 5 items
dat_summary <- dat_summary[num_intrusions<10]          # keep only lists with fewer than 10 intrusions
dat_summary[,numlists:=.N,keyby=id]
dat_summary <- dat_summary[numlists==3]                # keep only people who have three good lists
dat_summary <- dat_summary[id!="R_YYYKvzW09K92Hjb"]    # participant (list 1) lists only instruments
ids<-unique(dat_summary[,id])

# load item-level data and clean-up
dat<-fread('switch_data_20191105.csv')
dat<-dat[id %in% ids]
#badids <- unique(dat[rt==-99,id])               # subjects with at least one -99 rt
#dat <- dat[!(id %in% badids)]                   # remove those subjects

dat[,switch:=as.integer(switch)]
dat[,clusternum:=as.integer(clusternum)]
dat <- dat[switch != -1]                        # ignore first response in each list

# merge demographics with data
demographics <- fread('demographics_20191021.csv')
setkey(demographics,id)
setkey(dat,id)
dat <- merge(dat,demographics,all.x=TRUE)
dat_summary <- merge(dat_summary,demographics,all.x=TRUE)

# bin EDUC
dat[EDUC==8,EDUC_simple:=4]
dat[EDUC==7,EDUC_simple:=4]
dat[EDUC==6,EDUC_simple:=4]
dat[EDUC==5,EDUC_simple:=3]
dat[EDUC==4,EDUC_simple:=2]
dat[EDUC==3,EDUC_simple:=2]
dat[EDUC==2,EDUC_simple:=1]
dat[EDUC==1,EDUC_simple:=1]
dat <- dat[!is.na(EDUC_simple)]     # remove people with missing demographics

# bin ages
dat[CURRAGE<quantile(CURRAGE)[2],age_quantile:=1]
dat[CURRAGE>=quantile(CURRAGE)[2] & CURRAGE<quantile(CURRAGE)[3],age_quantile:=2]
dat[CURRAGE>=quantile(CURRAGE)[3] & CURRAGE<quantile(CURRAGE)[4],age_quantile:=3]
dat[CURRAGE>=quantile(CURRAGE)[4],age_quantile:=4]

# used for simulations
# n is number of clusters to sample, use NULL for the whole data set
sample_data <- function(dat, n=NULL, shuffle_rts=FALSE, replacement=TRUE) {
    fakedata <- copy(dat)
    if (!is.null(n)) { 
        clusterids <- unique(fakedata[,clusterid])
        clusters_to_sample <- sample(clusterids, n, replace=replacement)
        clusters_to_sample<-data.table(clusterid=clusters_to_sample)
        fakedata <- fakedata[clusters_to_sample, on="clusterid"]
    } 
    if (shuffle_rts) {
        fakert <- sample(fakedata[,rt])      # shuffle RTs across sample
        fakedata[,rt := fakert]
    }
    fakedata <- set_timing(fakedata)
}

# add "switch cost" for each cluster (time to enter present patch, i.e., rt for 0th item in cluster)
# there will be some NAs
set_timing <- function(dat) {
    dat[,cumrt:=NULL]
    dat[,switchcost:=NULL]
    tmp<-dat[switch==0,.(id,listnum,clusternum,switchcost=rt)]
    setkey(tmp,id,listnum,clusternum)
    setkey(dat,id,listnum,clusternum)
    dat<-merge(dat,tmp,all.x=T)
    dat[,cumrt:=cumsum(rt)-switchcost,keyby=.(id,listnum,clusternum)]       # time spent in patch after switch
    dat[,maxswitch:=max(switch),keyby=.(id,listnum,clusternum)]             # how many items were listed in this patch
    return(dat)
}

# total number of clusters, including clusters with only 1 item (left with no additional gain after switch)
# calculate foraging curve
oft_curve <- function(dat, cutoff=60000) {
    total_num_clusters <- nrow(dat[,.N,keyby=.(id,listnum,clusternum)])   # includes 0s
    gains <- c()
    #rt_list <- seq(0,60000,100)            # faster for groups, slower for individuals
    rt_list <- sort(unique(dat[cumrt<=cutoff,cumrt]))
    for (rt_threshold in rt_list) {
        gain <- 1 + sum(dat[(switch != 0) & (cumrt<=rt_threshold),max(switch),keyby=.(id,listnum,clusternum)][,V1])/total_num_clusters
        gains <- c(gains, gain)
    }
    return(data.table(rt=rt_list,gain=gains))
}

switch_cost <- function(dat) {
    return(mean(dat[switch==0,rt]))
}

within_patch <- function(dat) {
    return(mean(dat[(switch!=0) & (switch==maxswitch),cumrt], na.rm=T))     # na.rm=T drops clusternum==0 from calculation
}

optimal_ror <- function(dat, curve=NULL) {
    sc <- switch_cost(dat)
    wip <- within_patch(dat)
    if (is.null(curve)) {
        curve <- oft_curve(dat)
    }
    total_num_clusters <- nrow(dat[,.N,keyby=.(id,listnum,clusternum)])   # includes 0s

    # rate of return
    x1 <- -sc
    y1 <- 1

    slope_optimal <- 0
    intercept_optimal <- 0
    wip_optimal <- 0
    xs <- curve[,rt]
    for (i in seq(nrow(curve))) {
        x2 <- curve[i,rt]
        y2 <- curve[i,gain]
        slope <- (y2-y1)/(x2-x1)    # rate of return
        if (slope > slope_optimal) {
            slope_optimal <- slope
            wip_optimal <- x2
        }
    }
    return(c(wip_optimal, slope_optimal))
}

# younger - optimal     6962 vs actual 7030, median age 33; 25--43; diff = 68ms
# older - optimal 7956 vs actual 8092, median age 49, 44--69; diff = 136ms

find_slope <- function(dat, return_all_params=FALSE) {
    sc <- switch_cost(dat)
    wip <- within_patch(dat)
    curve <- oft_curve(dat)

    x1 <- -sc
    y1 <- 1
    x2_actual <- wip

    a <- which(curve[,rt]<wip)
    b <- which(curve[,rt]>=wip)
    x2a <- curve[a[length(a)],rt]
    y2a <- curve[a[length(a)],gain]
    x2b <- curve[b[1],rt]
    y2b <- curve[b[1],gain]
    m <- (y2b-y2a)/(x2b-x2a)
    b <- y2a - m*x2a
    y2_actual <- m*wip + b

    slope_actual <- (y2_actual-y1)/(x2_actual-x1)    # rate of return
    if (return_all_params) {
        c(sc, wip, slope_actual)
    } else {
        slope_actual
    }
}

plot_oft <- function(dat) {
    sc <- switch_cost(dat)
    wip <- within_patch(dat)
    curve <- oft_curve(dat)
    total_num_clusters <- nrow(dat[,.N,keyby=.(id,listnum,clusternum)])   # includes 0s

    # rate of return
    x1 <- -sc
    y1 <- 1
    x2_actual <- wip

    # interpolate to find y2
    a <- which(curve[,rt]<wip)
    b <- which(curve[,rt]>=wip)
    x2a <- curve[a[length(a)],rt]
    y2a <- curve[a[length(a)],gain]
    x2b <- curve[b[1],rt]
    y2b <- curve[b[1],gain]
    m <- (y2b-y2a)/(x2b-x2a)
    b <- y2a - m*x2a
    y2_actual <- m*wip + b

    #y2_actual <- 1 + sum(dat[(switch != 0) & (cumrt<=wip),max(switch),keyby=.(id,listnum,clusternum)][,V1])/total_num_clusters
    slope_actual <- (y2_actual-y1)/(x2_actual-x1)    # rate of return
    intercept_actual <- 1-slope_actual*-sc

    vals <- optimal_ror(dat, curve=curve)
    wip_optimal <- vals[1]
    slope_optimal <- vals[2]
    intercept_optimal <- 1-slope_optimal*-sc
    
    oft_plot<-ggplot(curve,aes(x=rt,y=gain)) + geom_line() + geom_point(aes(x=-sc,y=1)) + geom_vline(xintercept=wip,linetype="dotted",color="red") + geom_abline(intercept=intercept_actual,slope=slope_actual,linetype="dashed") + geom_vline(xintercept=wip_optimal,linetype="dotted",color="green") + geom_abline(intercept=intercept_optimal,slope=slope_optimal,linetype="dotted") + theme_classic()
    oft_plot
}

plot_byclusternum <- function(dat) {
    curve1 <- oft_curve(dat[clusternum==1])
    curve2 <- oft_curve(dat[clusternum==2])
    curve3 <- oft_curve(dat[clusternum==3])
    curve4 <- oft_curve(dat[clusternum==4])
    curve5 <- oft_curve(dat[clusternum==5])
    curve6 <- oft_curve(dat[clusternum==6])
    curve1[,clusternum:=1]
    curve2[,clusternum:=2]
    curve3[,clusternum:=3]
    curve4[,clusternum:=4]
    curve5[,clusternum:=5]
    curve6[,clusternum:=6]
    curve <- rbind(curve1,curve2,curve3,curve4,curve5,curve6)
    curve[,clusternum:=factor(clusternum)]    
    curve[,listnum:=factor(clusternum)]
    ggplot(curve[rt<20000],aes(x=rt,y=gain,color=clusternum)) + geom_line()
}

plot_bylistnum <- function(dat) {
    curve1 <- oft_curve(dat[listnum==0])
    curve2 <- oft_curve(dat[listnum==1])
    curve3 <- oft_curve(dat[listnum==2])
    curve1[,listnum:=1]
    curve2[,listnum:=2]
    curve3[,listnum:=3]
    curve <- rbind(curve1,curve2,curve3)
    curve[,listnum:=factor(listnum)]
    ggplot(curve[rt<20000],aes(x=rt,y=gain,color=listnum)) + geom_line()
}

plot_byeduc <- function(dat) {
    curve1 <- oft_curve(dat[EDUC_simple==1])
    curve2 <- oft_curve(dat[EDUC_simple==2])
    curve3 <- oft_curve(dat[EDUC_simple==3])
    curve4 <- oft_curve(dat[EDUC_simple==4])
    curve1[,EDUC:=1]
    curve2[,EDUC:=2]
    curve3[,EDUC:=3]
    curve4[,EDUC:=4]
    curve <- rbind(curve1,curve2,curve3,curve4)
    curve[,EDUC:=factor(EDUC)]
    ggplot(curve[rt<20000],aes(x=rt,y=gain,color=EDUC)) + geom_line()
}

plot_byage <- function(dat) {
    curve1 <- oft_curve(dat[age_quantile==1])
    curve2 <- oft_curve(dat[age_quantile==2])
    curve3 <- oft_curve(dat[age_quantile==3])
    curve4 <- oft_curve(dat[age_quantile==4])
    curve1[,age:=1]
    curve2[,age:=2]
    curve3[,age:=3]
    curve4[,age:=4]
    curve <- rbind(curve1,curve2,curve3,curve4)
    curve[,age:=factor(age)]
    ggplot(curve[rt<20000],aes(x=rt,y=gain,color=age)) + geom_line()
}


plot_byage_split<- function(dat) {
    curve1 <- oft_curve(dat[age_quantile==1 | age_quantile==2 | age_quantile==3])
    curve2 <- oft_curve(dat[age_quantile==4])
    curve1[,age:=1]
    curve2[,age:=2]
    curve <- rbind(curve1,curve2)
    curve[,age:=factor(age)]
    ggplot(curve[rt<10000],aes(x=rt,y=gain,color=age)) + geom_line() + theme_classic()
}


# calulate deviance from optimal for each participant
# correlate with age
ror_per_person <- function(dat) {
    ids <- unique(dat[,id])
    ror <- data.table()
    count <- 1
    for (i in ids) {
        x <- within_patch(dat[id==i])
        y <- optimal_ror(dat[id==i])[1]
        ror <- rbind(ror, list(id=i, wip=x, wip_optimal=y))
        cat(count,i,'\n')
        count <- count + 1
    }
    write.csv(ror,file="oft.csv",row.names=FALSE,quote=FALSE)
    return(ror)
}

ror_per_list <- function(dat) {
    ids <- unique(dat[,id])
    numlists <- unique(dat[,listnum])
    ror <- data.table()
    count <- 1
    for (i in ids) {
        for (j in numlists) {
            x <- within_patch(dat[id==i & listnum==j])
            y <- optimal_ror(dat[id==i & listnum==j])[1]
            ror <- rbind(ror, list(id=i, listnum=j, wip=x, wip_optimal=y))
            cat(count,i,'\n')
            count <- count + 1
        }
    }
    write.csv(ror,file="oft.csv",row.names=FALSE,quote=FALSE)
    return(ror)
}

# works with single list only
plot_oft_over_time <- function(dat) {
    dat[,itemnum:=1:.N,keyby=.(id,listnum)]     # add item numbers per list
    newplot <- data.table()
    itemnums <- unique(dat[,itemnum])
    for (i in itemnums) {
        nextnum <- i+1
        if (dat[i,switch==0]) {
            switch_or_no <- "switch" 
        } else {
            switch_or_no <- "not_a switch"
        }
        mean_between <- dat[(switch==0) & (itemnum <= i),mean(rt,na.rm=T)]
        cumrt <- dat[i,cumrt]
        newplot <- rbind(newplot, list(itemnum=i, variable="between", value=mean_between))
        newplot <- rbind(newplot, list(itemnum=i, variable=switch_or_no, value=cumrt))
    }
    
    ggplot() + geom_line(data=newplot[variable=="between"],aes(x=itemnum,y=value)) + geom_point(data=newplot[variable!="between"],aes(x=itemnum,y=value,color=variable)) + ylab("RT") + ggtitle("Black line indicates mean between cluster time") + geom_line(data=dat,aes(x=itemnum,y=cumrt,group=factor(clusternum)),size=0.1)
}

switchdat<-dat_summary[,.(num_items_listed,num_cluster_switches),keyby=.(id,listnum)]
setkey(switchdat,id,listnum)
setkey(dat,id,listnum)
dat<-merge(dat,switchdat,all.x=T)

dat[CURRAGE<quantile(CURRAGE)[2],age_quantile:=1]
dat[CURRAGE>=quantile(CURRAGE)[2] & CURRAGE<quantile(CURRAGE)[3],age_quantile:=2]
dat[CURRAGE>=quantile(CURRAGE)[3] & CURRAGE<quantile(CURRAGE)[4],age_quantile:=3]
dat[CURRAGE>=quantile(CURRAGE)[4],age_quantile:=4]

# convert to factor
dat[,depressxs:=factor(depressxs)]
dat[,GENDER:=factor(GENDER)]
dat[,id:=factor(id)]
dat[,age_quantile:=factor(age_quantile)]

# assign unique ids to each cluster for sampling
idnums<-dat[,.N,keyby=.(id,listnum,clusternum)][,clusterid:=1:.N]
idnums[,N:=NULL]
setkey(dat,id,listnum,clusternum)
setkey(idnums,id,listnum,clusternum)
dat<-merge(dat,idnums)

#sample(dat[,clusterid],n)

dat <- set_timing(dat)

sample_sims <- function(dat) {

    output_file <- "oft_sims.csv"

    headers <- c("sample_num",
                    "sample_size", 
                    "sample_slope_optimal", 
                    "sample_wip_optimal",
                    "shuffle_slope_optimal", 
                    "shuffle_wip_optimal",
                    "sample_slope_actual",
                    "sample_wip_actual",
                    "sample_switchcost_actual",
                    "shuffle_slope_actual",
                    "shuffle_wip_actual",
                    "shuffle_switchcost_actual",
                    "sample_abs_diff",
                    "shuffle_abs_diff")

    cat(headers,"\n", file=output_file, sep=",", append = FALSE)

    sample_sizes <- seq(10, 10000, 10)  # number of clusters in sample (10 through 10,000 in increments of 10)
    num_samples <- 100  # number of simulations for each sample size
    for (sample_size in sample_sizes) {
        for (sample_num in seq(num_samples)) {
            # sample data
            sampledat <- sample_data(dat, n=sample_size)

            # shuffle RTs for fake data
            fakedata <- copy(sampledat)
            fakert <- sample(fakedata[,rt])      # shuffle RTs across sample
            fakedata[,rt := fakert]
            fakedata <- set_timing(fakedata)
       
            # optimal for sample data    
            optimals <- optimal_ror(sampledat)
            sample_wip_optimal <- optimals[1]
            sample_slope_optimal <- optimals[2]
            
            # optimal for fake data    
            optimals <- optimal_ror(fakedata)
            shuffle_wip_optimal <- optimals[1]
            shuffle_slope_optimal <- optimals[2]
            
            # actual for sample data
            params <- find_slope(sampledat, return_all_params=TRUE)
            sample_switchcost_actual <- params[1]
            sample_wip_actual <- params[2]
            sample_slope_actual <- params[3]

            # actual for fake data
            params <- find_slope(fakedata, return_all_params=TRUE)
            shuffle_switchcost_actual <- params[1]
            shuffle_wip_actual <- params[2]
            shuffle_slope_actual <- params[3]
            
            #cat(sample_num,diff,"\n")
            x <- c(sample_num,
                    sample_size, 
                    sample_slope_optimal, 
                    sample_wip_optimal,
                    shuffle_slope_optimal, 
                    shuffle_wip_optimal,
                    sample_slope_actual,
                    sample_wip_actual,
                    sample_switchcost_actual,
                    shuffle_slope_actual,
                    shuffle_wip_actual,
                    shuffle_switchcost_actual,
                    abs(sample_wip_optimal - sample_wip_actual),
                    abs(shuffle_wip_optimal - shuffle_wip_actual))
        
            cat(x,"\n", file=output_file, sep=",", append = TRUE)
    }}
}

sample_byage <- function(dat, sample_size=1000, num_samples=1000, grouplabel="NULL", output_file="oft_byage.csv", replacement=TRUE) {
    headers <- c("group_label",
                    "mean_age",
                    "sample_num",
                    "sample_size", 
                    "sample_slope_optimal", 
                    "sample_wip_optimal",
                    "sample_slope_actual",
                    "sample_wip_actual",
                    "sample_switchcost_actual",
                    "sample_abs_diff")
    cat(headers,"\n", file=output_file, sep=",", append = FALSE)

    clusterids <- unique(dat[,clusterid])

    for (sample_num in seq(num_samples)) {
        clusters_to_sample <- sample(clusterids, sample_size, replace=replacement)
        clusters_to_sample<-data.table(clusterid=clusters_to_sample)
        sampledat <- copy(dat[clusters_to_sample, on="clusterid"])
        mean_age <- sampledat[,mean(CURRAGE)]

        # optimal for sample data    
        optimals <- optimal_ror(sampledat)
        sample_wip_optimal <- optimals[1]
        sample_slope_optimal <- optimals[2]
  
        # actual for sample data
        params <- find_slope(sampledat, return_all_params=TRUE)
        sample_switchcost_actual <- params[1]
        sample_wip_actual <- params[2]
        sample_slope_actual <- params[3]
        
        x <- c(grouplabel,
                mean_age,
                sample_num, 
                sample_size, 
                sample_slope_optimal,
                sample_wip_optimal, 
                sample_slope_actual,
                sample_wip_actual,
                sample_switchcost_actual,
                abs(sample_wip_optimal - sample_wip_actual))
    
        cat(x,"\n", file=output_file, sep=",", append = TRUE)
        
    }
}


sample_by_ss <- function(dat, num_samples=1000, output_file="oft_by_ss.csv") {
    headers <- c("id",
                "age",
                "educ", 
                "sample_num", 
                "wip_optimal",
                "slope_optimal",
                "switchcost_actual",
                "wip_actual",
                "slope_actual",
                "abs_diff",
                "sample_wip_optimal",
                "sample_slope_optimal",
                "sample_switchcost_actual",
                "sample_wip_actual",
                "sample_slope_actual",
                "sample_abs_diff"
                )
    cat(headers,"\n", file=output_file, sep=",", append = FALSE)

    ids <- unique(dat[,id])
    for (idx in ids) {
        # optimal
        optimals <- optimal_ror(dat[id==idx])
        wip_optimal <- optimals[1]
        slope_optimal <- optimals[2]
        
        # actual
        params <- find_slope(dat[id==idx], return_all_params=TRUE)
        switchcost_actual <- params[1]
        wip_actual <- params[2]
        slope_actual <- params[3]
       
        age <- unique(dat[id==idx,CURRAGE])
        educ <- unique(dat[id==idx,EDUC])
        oft_diff <- abs(wip_actual - wip_optimal)
        
        for (sample_num in seq(num_samples)) {
      
            sampledat <- sample_data(dat[id==idx], shuffle_rts=TRUE)

            # optimal for shuffled data
            optimals <- optimal_ror(sampledat)
            sample_wip_optimal <- optimals[1]
            sample_slope_optimal <- optimals[2]
            
            # actual for shuffled data 
            params <- find_slope(sampledat, return_all_params=TRUE)
            sample_switchcost_actual <- params[1]
            sample_wip_actual <- params[2]
            sample_slope_actual <- params[3]

            sample_oft_diff <- abs(sample_wip_actual - sample_wip_optimal)

            x <- c(idx,
                   age,
                   educ,
                   sample_num, 
                   wip_optimal,
                   slope_optimal,
                   switchcost_actual,
                   wip_actual,
                   slope_actual,
                   oft_diff,
                   sample_wip_optimal, 
                   sample_slope_optimal,
                   sample_switchcost_actual,
                   sample_wip_actual,
                   sample_slope_actual,
                   sample_oft_diff)
        
            cat(x,"\n", file=output_file, sep=",", append = TRUE)

        }
            
    }
}

