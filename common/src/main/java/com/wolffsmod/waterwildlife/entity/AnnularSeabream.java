package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Annular seabream, Ringelbrasse, sparaillon. The small seabream of the seagrass, with a black ring round the tail root. */
public class AnnularSeabream extends WildFish
{
    public AnnularSeabream(EntityType<? extends AnnularSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANNULAR_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.annular_seabream.";
    }
}
