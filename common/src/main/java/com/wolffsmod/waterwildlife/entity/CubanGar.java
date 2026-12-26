package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cuban Gar, Kubanischer Knochenhecht, Lépisosté de Cuba. */
public class CubanGar extends WildFish
{
    public CubanGar(EntityType<? extends CubanGar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CUBAN_GAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cuban_gar.";
    }
}
