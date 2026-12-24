package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant freshwater stingray, Riesen-Süßwasserstechrochen, raie géante du Mékong. One of the largest fish of rivers. */
public class GiantFreshwaterStingray extends WildFish
{
    public GiantFreshwaterStingray(EntityType<? extends GiantFreshwaterStingray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_FRESHWATER_STINGRAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_freshwater_stingray.";
    }
}
