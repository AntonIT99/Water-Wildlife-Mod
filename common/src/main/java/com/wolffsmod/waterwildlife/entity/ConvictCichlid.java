package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Convict Cichlid, Nigro, Nigro. */
public class ConvictCichlid extends WildFish
{
    public ConvictCichlid(EntityType<? extends ConvictCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CONVICT_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.convict_cichlid.";
    }
}
