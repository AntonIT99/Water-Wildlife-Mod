package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Axillary seabream, Achselfleckbrasse, pageot acarné. A black spot where the pectoral fin begins. */
public class AxillarySeabream extends WildFish
{
    public AxillarySeabream(EntityType<? extends AxillarySeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AXILLARY_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.axillary_seabream.";
    }
}
