package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Midas Cichlid, Zitronenbuntbarsch, Cichlidé Midas. */
public class MidasCichlid extends WildFish
{
    public MidasCichlid(EntityType<? extends MidasCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MIDAS_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.midas_cichlid.";
    }
}
