package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sardine cichlid, Kärpflingsbuntbarsch, cichlidé sardine. Shoals in open water, unlike most cichlids. */
public class SardineCichlid extends WildFish
{
    public SardineCichlid(EntityType<? extends SardineCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SARDINE_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sardine_cichlid.";
    }
}
