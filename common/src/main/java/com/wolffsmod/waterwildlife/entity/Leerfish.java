package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Leerfish, Gabelmakrele, liche. A large silver hunter of the shore with a lateral line in a great wave. */
public class Leerfish extends WildFish
{
    public Leerfish(EntityType<? extends Leerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LEERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.leerfish.";
    }
}
