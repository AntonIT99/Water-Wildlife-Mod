package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Striped eel catfish, Gestreifter Korallenwels, poisson-chat rayé. The only catfish of coral reefs. */
public class StripedEelCatfish extends WildFish
{
    public StripedEelCatfish(EntityType<? extends StripedEelCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STRIPED_EEL_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.striped_eel_catfish.";
    }
}
