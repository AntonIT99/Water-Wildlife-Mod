package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Purple sea urchin, Steinseeigel, oursin violet. Grazes the rocks of the Mediterranean bare. */
public class PurpleSeaUrchin extends WildWalker
{
    public PurpleSeaUrchin(EntityType<? extends PurpleSeaUrchin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PURPLE_SEA_URCHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.purple_sea_urchin.";
    }
}
