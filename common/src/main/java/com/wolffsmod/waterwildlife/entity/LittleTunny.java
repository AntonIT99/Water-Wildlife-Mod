package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Little tunny, Thonine, thonine commune. A small tuna of the coast with wavy lines on its back. */
public class LittleTunny extends WildFish
{
    public LittleTunny(EntityType<? extends LittleTunny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LITTLE_TUNNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.little_tunny.";
    }
}
