function make_figures()
% Reproduce Figs. 4, 5 and 7 of the Chinese DS-SOD review manuscript.
% MATLAB R2024b, no extra toolboxes. Run from this folder: make_figures
root = fileparts(mfilename('fullpath'));
inp = fullfile(root,'data'); out = fullfile(root,'output');
if ~isfolder(out), mkdir(out); end
loadcsv = @(name) readtable(fullfile(inp,name),'TextType','string','Encoding','UTF-8');
datasets = ["ORSSD","EORSSD","ORSI-4199"];
C = loadcsv('curves.csv'); A = loadcsv('replacement.csv'); P = loadcsv('paired.csv');
ci = pairedCI(P,datasets);
writetable(ci,fullfile(out,'paired_ci.csv'));
disp(ci);
thresholdPlot(C,datasets,out);
ablationPlot(A,out);
forestPlot(ci,out);
end

function summary = pairedCI(p,ds)
% Resample the same image indices for every comparator, independently by set.
% Preserve each test-set size and weight each set 1/3 in the macro result.
assert(height(p)==2999 && numel(unique(p.image))==2999);
names = ["four_view","ensemble","risk"];
counts = [200,600,2199]; B = 5000;
stream = RandStream('mt19937ar','Seed',42);
samples = zeros(B,3,4); means = zeros(4,3);
for k=1:3
    rows = startsWith(p.image,erase(ds(k),"-")+"/"); n = counts(k);
    assert(nnz(rows)==n);
    d = p.guarded(rows)-p{rows,names};
    assert(all(isfinite(d),'all'));
    means(k,:) = mean(d,1);
    for j=1:100:B
        ii = randi(stream,n,n,100);
        for r=1:3
            v = d(:,r);
            samples(j:j+99,r,k) = mean(v(ii),1)';
        end
    end
end
samples(:,:,4) = mean(samples(:,:,1:3),3);
means(4,:) = mean(means(1:3,:),1);
% Linear interpolation at rank 1+(B-1)*p, as in NumPy's linear quantile.
s = sort(samples,1); ix = 1+(B-1)*[.025 .975]; u = floor(ix); w = ix(:)-u(:);
q = (1-w).*s(u,:,:)+w.*s(u+1,:,:);
lo = squeeze(q(1,:,:))'; hi = squeeze(q(2,:,:))';
dataset = repmat([ds,"Macro"]',3,1); baseline = repelem(names',4);
summary = table(dataset,baseline,means(:),lo(:),hi(:), ...
    'VariableNames',{'dataset','baseline','gain','lower','upper'});
end

function f = canvas(h)
f=figure('Visible','off','Color','white','Units','pixels', ...
    'Position',[60 50 940 h],'Renderer','painters','DefaultAxesFontName','Times New Roman', ...
    'DefaultTextFontName','Times New Roman','DefaultAxesFontSize',14);
end

function ax=panel(f,pos)
ax=axes(f,'Position',pos,'Box','off','TickDir','out','LineWidth',.8, ...
    'XColor',[.13 .17 .23],'YColor',[.13 .17 .23],'GridColor',[.43 .51 .6], ...
    'GridAlpha',.22,'TickLength',[.015 .015]);
hold(ax,'on'); grid(ax,'on');
end

function savePlot(f,out,stem)
% Keep margins during tight export and embed fonts in vector PDFs.
annotation(f,'rectangle',[.001 .001 .998 .998],'Color','white','LineWidth',.1);
drawnow;
exportgraphics(f,fullfile(out,stem+".pdf"),'ContentType','vector','BackgroundColor','white');
exportgraphics(f,fullfile(out,stem+".png"),'Resolution',360,'BackgroundColor','white');
close(f);
end

function thresholdPlot(c,ds,out)
f=canvas(570);
methods=["Decoder","Stage 4 + neck","SAM2-RS","Ensemble","DS-SOD / Guarded"];
colors=[.33 .40 .50; .54 .27 .62; .00 .48 .38; .04 .32 .71; .82 .23 .06];
styles={':','-.','-','--','-'};
assert(height(c)==12*256);
for k=1:3
    x=.106+(k-1)*.301;
    a=panel(f,[x .692 .254 .215]); b=panel(f,[x .378 .254 .215]);
    d=panel(f,[x .171 .254 .118]);
    list=1:5;
    if k==3, list=4:5; end
    % Draw dashed ensemble over the solid line to expose coincidences.
    for j=intersect([1 2 3 5 4],list,'stable')
        t=sortrows(c(c.dataset==ds(k) & c.method==methods(j),:),'threshold_index');
        assert(isequal(t.threshold_index,(0:255)') && all(isfinite(t{:,4:7}),'all'));
        args={'Color',colors(j,:),'LineStyle',styles{j},'LineWidth',1.85-.55*(j==4)};
        h(j)=plot(a,t.R,t.P,args{:}); %#ok<AGROW>
        plot(b,t.threshold_index,t.F,args{:});
        if j==5, fullF=t.F; elseif j==4, baselineF=t.F; end
    end
    title(a,ds(k),'FontSize',16);
    axis(a,[0 1 0 1]); xticks(a,0:.25:1); yticks(a,0:.25:1);
    xlabel(a,'Recall'); 
    axis(b,[0 255 0 1]); xticks(b,[0 64 128 192 255]); yticks(b,0:.25:1);
    delta=(fullF-baselineF)*1000;
    assert(max(abs(delta))<3);
    yline(d,0,'-','Color',[.25 .29 .35]);
    plot(d,0:255,delta,'Color',[.66 .18 .04],'LineWidth',1.35);
    axis(d,[0 255 -3 3]); yticks(d,[-3 0 3]); xticks(d,[0 64 128 192 255]);
    xlabel(d,'Threshold (8-bit)');
    if k==1
        ylabel(a,'Precision'); ylabel(b,'F_{\beta}'); ylabel(d,'10^3 \Delta F_{\beta}');
        lh=h;
    end
    if k==3
        text(a,.05,.18,'Ensemble and DS-SOD only','FontSize',12,'Color',[.22 .25 .32]);
    end
end
lg=legend(lh,{'Decoder','Stage 4 + neck','SAM2-RS','Ensemble','DS-SOD (full)'}, ...
    'Orientation','horizontal','FontSize',14,'Box','off');
lg.Units='normalized'; lg.Position=[.16 .014 .76 .051];
savePlot(f,out,"fig04_curves");
end

function ablationPlot(a,out)
f=canvas(315); ds=["ORSI-4199","EORSSD"];
colors=[.03 .32 .65;.81 .24 .05]; markers={'o','d'};
assert(height(a)==6);
for k=1:2
    t=sortrows(a(a.dataset==ds(k),:),'seed');
    assert(isequal(t.seed,[42;43;44]));
    gains=1000*([t.q50 t.q100]-t.q0);
    gains=[gains;mean(gains,1)]; %#ok<AGROW>
    ax=panel(f,[.106+(k-1)*.488 .319 .372 .524]);
    ax.YGrid='off'; ylim(ax,[.5 4.5]); yticks(ax,1:4);
    yticklabels(ax,{'Mean','Seed 44','Seed 43','Seed 42'});
    if k==1, xlim(ax,[-.1 .82]); xticks(ax,0:.2:.8);
    else, xlim(ax,[-1.4 9]); xticks(ax,[-1 0 2 4 6 8]); end
    xline(ax,0,'-','Color',[.18 .22 .28],'LineWidth',1);
    yline(ax,1.5,':','Color',[.45 .48 .52]);
    for j=1:2
        y=(4:-1:1)' + (1.5-j)*.33;
        h(j)=plot(ax,gains(:,j),y,markers{j},'MarkerSize',7.5, ...
            'MarkerFaceColor',colors(j,:),'MarkerEdgeColor',colors(j,:)); %#ok<AGROW>
        text(ax,gains(4,j)+.032*diff(xlim(ax)),y(4),sprintf('%+.3f',gains(4,j)), ...
            'FontSize',13,'Color',colors(j,:),'FontWeight','bold');
    end
    title(ax,ds(k),'FontSize',16);
    xlabel(ax,'10^3 \Delta S_{\alpha}  vs.  q = 0');
end
lg=legend(h,{'q = 0.5   Mixed groups','q = 1   Real groups when available'}, ...
    'Box','off','Orientation','horizontal','FontSize',14);
lg.Units='normalized'; lg.Position=[.22 .028 .60 .08];
savePlot(f,out,"fig05_replacement");
end

function forestPlot(c,out)
f=canvas(300);
labels={'vs. four-view mean','vs. ensemble gate','vs. risk gate'};
limits=[-1 9;-.45 1;-.1 .19];
ticks={[-1 0 2 4 6 8],[-.4 0 .4 .8],[-.08 0 .08 .16]};
for k=1:3
    ax=panel(f,[.167+(k-1)*.285 .25 .238 .607]); ax.YGrid='off';
    xlim(ax,limits(k,:)); xticks(ax,ticks{k}); ylim(ax,[.55 4.7]); yticks(ax,1:4);
    if k==1
        yticklabels(ax,{'Macro mean','ORSI-4199 (2199)','EORSSD (600)','ORSSD (200)'});
    else, yticklabels(ax,{}); end
    title(ax,labels{k},'FontSize',15);
    xline(ax,0,'--','LineWidth',1.1,'Color',[.27 .3 .35]);
    yline(ax,1.55,':','Color',[.45 .48 .52]);
    for j=1:4
        y=5-j; row=c(4*(k-1)+j,:);
        v=1000*[row.gain row.lower row.upper];
        assert(v(2)>limits(k,1) && v(3)<limits(k,2));
        col=[.03 .34 .55]; marker='o';
        if j==4, col=[.76 .22 .04]; marker='d'; end
        plot(ax,v(2:3),[y y],'-','Color',col,'LineWidth',1.7);
        for a=v(2:3), plot(ax,[a a],y+[-.09 .09],'Color',col,'LineWidth',1.3); end
        plot(ax,v(1),y,marker,'MarkerFaceColor',col,'MarkerEdgeColor',col,'MarkerSize',6);
        text(ax,v(1),y+.31,sprintf('%+.3f',v(1)),'HorizontalAlignment','center', ...
            'Color',col,'FontSize',13,'FontWeight','bold');
    end
    xlabel(ax,'10^3 \Delta S_{\alpha}  (95% CI)');
end
savePlot(f,out,"fig07_intervals");
end
