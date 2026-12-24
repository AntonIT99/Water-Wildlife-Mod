package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Hogfish, Eber-Lippfisch, labre capitaine. Long snout and three long dorsal spines. */
public class Hogfish extends WildFish
{
    public Hogfish(EntityType<? extends Hogfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HOGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.hogfish.";
    }
}
