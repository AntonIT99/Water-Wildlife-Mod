package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red-tailed Black Shark, Feuerschwanz-Fransenlipper, Labéo à queue rouge. */
public class RedTailedBlackShark extends WildFish
{
    public RedTailedBlackShark(EntityType<? extends RedTailedBlackShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_TAILED_BLACK_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_tailed_black_shark.";
    }
}
