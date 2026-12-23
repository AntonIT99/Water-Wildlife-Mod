package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Antarctic silverfish, Antarktischer Silberfisch, calandre antarctique. Hangs in icy water in shoals, and nearly everything there eats it. */
public class AntarcticSilverfish extends WildFish
{
    public AntarcticSilverfish(EntityType<? extends AntarcticSilverfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANTARCTIC_SILVERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.antarctic_silverfish.";
    }
}
