package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sharpsnout seabream, Spitzbrasse, sar à museau pointu. Striped seabream with a drawn-out snout. */
public class SharpsnoutSeabream extends WildFish
{
    public SharpsnoutSeabream(EntityType<? extends SharpsnoutSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHARPSNOUT_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sharpsnout_seabream.";
    }
}
