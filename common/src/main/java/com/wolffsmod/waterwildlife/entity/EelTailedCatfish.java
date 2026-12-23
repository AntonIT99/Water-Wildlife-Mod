package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Eel-tailed catfish, Aalschwanzwels, poisson-chat tandan. Its spines sting, and it is active at night. */
public class EelTailedCatfish extends WildFish
{
    public EelTailedCatfish(EntityType<? extends EelTailedCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EEL_TAILED_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.eel_tailed_catfish.";
    }
}
