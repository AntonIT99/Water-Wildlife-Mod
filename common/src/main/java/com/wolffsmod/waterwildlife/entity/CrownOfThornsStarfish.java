package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Crown-of-thorns starfish, Dornenkrone, acanthaster pourpre. Eats living corals; its spines are venomous. */
public class CrownOfThornsStarfish extends WildWalker
{
    public CrownOfThornsStarfish(EntityType<? extends CrownOfThornsStarfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CROWN_OF_THORNS_STARFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.crown_of_thorns_starfish.";
    }
}
