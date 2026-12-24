package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Narwhal, Narwal, narval. Mottled whale of the Arctic; the male carries a spiral tusk. */
public class Narwhal extends WildFish
{
    public Narwhal(EntityType<? extends Narwhal> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NARWHAL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.narwhal.";
    }
}
